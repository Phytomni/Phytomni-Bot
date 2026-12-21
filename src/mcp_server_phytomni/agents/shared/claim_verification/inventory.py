# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Atomic claim extraction, code-point occurrence tracking, and E3 scoping.

``extract_inventory`` slices raw ``FrozenAnswer.text`` by Python Unicode code
points without stripping citations, folding whitespace, or normalizing Unicode.
Complete segment traversal confirms processing completeness, not 100% semantic
recall against an independent human-annotated gold list.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from ....contracts.claim_evidence import (
    ID_PATTERN,
    ClaimInventoryItem,
    ClaimOccurrence,
    OriginalCitationCheck,
    VerificationTargets,
)
from .types import (
    ClaimProposal,
    ExtractionSegment,
    FrozenAnswer,
    InternalInventoryStatus,
    Inventory,
    SegmentClaimExtractor,
    SegmentResult,
    SegmentStatus,
    TextSpan,
    VerificationPlan,
)

_ID_RE: Final[re.Pattern[str]] = re.compile(ID_PATTERN)
_PARAGRAPH_BREAK_RE: Final[re.Pattern[str]] = re.compile(r"\n(?:[ \t]*\n)+")
_CITATION_GROUP_RE: Final[re.Pattern[str]] = re.compile(
    r"\[([^\[\]\n]{1,64})\]"
)
_NUMERIC_RANGE_RE: Final[re.Pattern[str]] = re.compile(
    r"^(\d+)\s*[-–]\s*(\d+)$"
)
_CITATION_LIKE_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:\d+(?:\s*[-–,;]\s*\d+)*"
    r"|[A-Za-z][A-Za-z0-9_.:-]{0,31}\d{4}[a-z]?)$"
)
_LEADING_DECOR_PREFIX_RE: Final[re.Pattern[str]] = re.compile(
    r"^[^\w\s]+[^\s]*[ \t]+(?=[A-Za-z])"
)
_HEADING_ONLY_RE: Final[re.Pattern[str]] = re.compile(
    r"^#{1,6}\s+(?:abstract|introduction|intro|methods?|results?"
    r"|discussion|conclusions?|summary|references|background"
    r"|摘要|引言|简介|背景|方法|实验方法|结果|讨论|结论|总结|参考文献)\s*$",
    re.IGNORECASE,
)
_TRAILING_PUNCT_RE: Final[re.Pattern[str]] = re.compile(r"[。.!?！？；;]+$")
_MULTI_SPACE_RE: Final[re.Pattern[str]] = re.compile(r"\s+")
_SPACE_BEFORE_PUNCT_RE: Final[re.Pattern[str]] = re.compile(
    r"\s+([,.;:!?，。；：！？])"
)
_CLAUSE_SPLIT_EN_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:,\s*(?:and|but|while|whereas)\s+|\s+(?:and|but|while|whereas)\s+)",
    re.IGNORECASE,
)
_CLAUSE_SPLIT_CN_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:并且|而且|同时|但是|然而|(?<!而)且|(?<!不)但)"
)
_ABBREV_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:\bet\s+al|\bfig|\bfigs|\be\.g|\bi\.e|\bvs|\bdr|\bno|\bp)\.$",
    re.IGNORECASE,
)
_EN_NEG_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:not|no|never|neither|nor|without|hardly|barely|seldom"
    r"|cannot|can't|don't|doesn't|didn't|isn't|aren't|wasn't|weren't"
    r"|won't|fails?\s+to|failed\s+to)\b",
    re.IGNORECASE,
)
_CN_NEG_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:并非|没有|不能|无法|尚未|难以|不|未|无)"
)
_EN_HEDGE_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:may|might|could|possibly|likely|potentially|probably"
    r"|appears?\s+to|suggests?|indicates?)\b",
    re.IGNORECASE,
)
_CN_HEDGE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:可能|或许|似乎|倾向于|提示)"
)
_POS_DIR_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:promot|increas|enhanc|activat|upregulat|induc|improv)e[sd]?\b"
    r"|\b(?:higher|exceeds?)\b"
    r"|(?:促进|增加|提高|增强|激活|上调|诱导|改善|高于|多于)",
    re.IGNORECASE,
)
_NEG_DIR_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:repress|suppress)(?:ed|es)?\b"
    r"|\b(?:inhibit|prevent|block)(?:ed|s)?\b"
    r"|\b(?:decreas|reduc|downregulat)e[sd]?\b"
    r"|\blower\b|(?:抑制|降低|减少|下调|减弱|阻止|阻碍|低于|少于)",
    re.IGNORECASE,
)
_CN_PRED_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:促进|抑制|调控|激活|诱导|导致|造成|引起|编码|结合|决定"
    r"|增强|减弱|上调|下调|阻止|阻碍|改善|赋予|增加|降低|减少|提高"
    r"|显著|高于|低于|多于|少于|表明|证明|显示|建议|推荐|参与|表达)"
)
_EN_KEY_VERB_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:promot\w*|repress\w*|inhibit\w*|suppress\w*|regulat\w*"
    r"|activat\w*|caus\w*|induc\w*|driv\w*|leads?\s+to|results?\s+in"
    r"|required\s+for|encod\w*|binds?|controls?|confers?|improv\w*"
    r"|enhanc\w*|reduc\w*|increas\w*|decreas\w*|prevent\w*|blocks?"
    r"|upregulat\w*|downregulat\w*|recommend\w*|shows?|demonstrat\w*"
    r"|confirm\w*|significant\w*|higher|lower|more\s+than|less\s+than"
    r"|compared\s+with|compared\s+to|therefore|thus|overall"
    r"|in\s+conclusion)\b",
    re.IGNORECASE,
)
_EN_COPULA_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:is|are|was|were|has|have|had|becomes?|remains?)\b",
    re.IGNORECASE,
)
_NUMERIC_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:p\s*[<>≤≥=]\s*\d+(?:\.\d+)?(?:e[+-]?\d+)?)"
    r"|(?:[<>≤≥]?\d+(?:\.\d+)?\s*(?:%|°c|℃|-fold|fold\b|mg|kg|g|ml|mm|cm)?)",
    re.IGNORECASE,
)
_QUALIFIER_EN_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:under\s+[A-Za-z][A-Za-z0-9-]*(?:\s+(?:stress|conditions?|trials?))?"
    r"|in\s+(?:field\s+trials?|greenhouse|vitro|vivo|seedlings?|roots?"
    r"|leaves?|panicles?)"
    r"|at\s+\d+(?:\.\d+)?\s*(?:°c|℃|k|m|mm|%|h|hr|days?)"
    r"|compared\s+(?:with|to)\s+[A-Za-z0-9_-]+(?:\s+[A-Za-z0-9_-]+)?"
    r"|p\s*[<>≤≥=]\s*\d+(?:\.\d+)?(?:e[+-]?\d+)?)",
    re.IGNORECASE,
)
_QUALIFIER_CN_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:在[^，。；]{1,16}(?:条件下|环境中|处理下|背景下|试验中|中|时)"
    r"|于[^，。；]{1,12}(?:条件下|处理下|中|时)"
    r"|与[^，。；]{1,16}相比"
    r"|相较于[^，。；]{1,16})"
)
_QUAL_PREFIX_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:under|in|at)\s+", re.IGNORECASE
)
_SENTENCE_END_CHARS: Final[frozenset[str]] = frozenset(".!?。！？；;")
_CONTEXT_WINDOW: Final[int] = 120
_MAX_RANGE_EXPAND: Final[int] = 20

type _ClaimGroup = tuple[str, str, tuple[str, ...], list[ClaimOccurrence]]


@dataclass(frozen=True, slots=True)
class _ValidatedOccurrence:
    text: str
    quote: str
    context: str
    span: TextSpan
    qualifiers: tuple[str, ...]
    original_citations: tuple[OriginalCitationCheck, ...]
    merge_key: tuple[object, ...]


@dataclass(frozen=True, slots=True)
class _SentenceSpan:
    start: int
    end: int
    trailing_refs: tuple[tuple[str, str], ...]
    trailing_has_unmapped: bool


@dataclass(frozen=True, slots=True)
class _SemanticFeatures:
    neg: frozenset[str]
    direction: frozenset[str]
    hedge: frozenset[str]
    numbers: frozenset[str]
    qualifiers: frozenset[str]


class _ProposalValidationError(ValueError):
    """Controlled validation failure without leaking private payloads."""

    def __init__(self, reason_code: str) -> None:
        super().__init__(reason_code)
        self.reason_code = reason_code


def _is_valid_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_valid_section_entry(entry: object, text_len: int) -> bool:
    if not isinstance(entry, tuple) or len(entry) != 3:
        return False
    sec_id, start, end = entry
    id_ok = isinstance(sec_id, str) and bool(_ID_RE.fullmatch(sec_id))
    bounds_ok = _is_valid_int(start) and _is_valid_int(end)
    return id_ok and bounds_ok and 0 <= start <= end <= text_len


def _validate_section_spans(
    text_len: int,
    section_spans: tuple[tuple[str, int, int], ...],
) -> list[tuple[str, int, int]] | None:
    if not all(_is_valid_section_entry(e, text_len) for e in section_spans):
        return None
    validated = sorted(section_spans, key=lambda item: (item[1], item[2]))
    prev_end = 0
    for _, start, end in validated:
        if start < prev_end:
            return None
        prev_end = end
    return validated


def _trim_span(text: str, start: int, end: int) -> tuple[int, int] | None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return (start, end) if start < end else None


def _append_paragraph_segments(
    raw_text: str,
    region_start: int,
    region_end: int,
    section_id: str | None,
    out: list[TextSpan],
) -> None:
    region = raw_text[region_start:region_end]
    cursor = 0
    for match in _PARAGRAPH_BREAK_RE.finditer(region):
        trimmed = _trim_span(
            raw_text, region_start + cursor, region_start + match.start()
        )
        if trimmed is not None:
            out.append(TextSpan(trimmed[0], trimmed[1], section_id))
        cursor = match.end()
    trimmed_tail = _trim_span(raw_text, region_start + cursor, region_end)
    if trimmed_tail is not None:
        out.append(TextSpan(trimmed_tail[0], trimmed_tail[1], section_id))


def _build_segments(
    raw_text: str,
    section_spans: tuple[tuple[str, int, int], ...],
) -> tuple[list[ExtractionSegment], bool]:
    if not raw_text.strip():
        return [], True
    validated = _validate_section_spans(len(raw_text), section_spans)
    if validated is None:
        return [], False
    bounds: list[TextSpan] = []
    regions: list[tuple[int, int, str | None]] = []
    cursor = 0
    for sec_id, sec_start, sec_end in validated:
        if sec_start > cursor:
            regions.append((cursor, sec_start, None))
        regions.append((sec_start, sec_end, sec_id))
        cursor = sec_end
    if cursor < len(raw_text):
        regions.append((cursor, len(raw_text), None))
    for r_start, r_end, r_sec_id in regions:
        _append_paragraph_segments(raw_text, r_start, r_end, r_sec_id, bounds)
    segments = [
        ExtractionSegment(
            segment_id=f"seg-{idx:03d}",
            text=raw_text[slice(span.start, span.end)],
            context=raw_text[
                slice(
                    max(0, span.start - _CONTEXT_WINDOW),
                    min(len(raw_text), span.end + _CONTEXT_WINDOW),
                )
            ],
            span=span,
        )
        for idx, span in enumerate(bounds, start=1)
    ]
    return segments, True


def _build_citation_lookup(
    raw_citation_map: tuple[tuple[str, str], ...],
) -> dict[str, tuple[str, str]]:
    valid = [
        (ref, doc_id)
        for ref, doc_id in raw_citation_map
        if isinstance(ref, str)
        and ref.strip()
        and isinstance(doc_id, str)
        and doc_id.strip()
    ]
    lookup = {ref: (ref, doc_id) for ref, doc_id in valid}
    for ref, doc_id in valid:
        alias = ref[1:-1].strip() if ref.startswith("[") else f"[{ref}]"
        if alias and (not ref.startswith("[") or ref.endswith("]")):
            lookup.setdefault(alias, (ref, doc_id))
    return lookup


def _expand_numeric_part(
    part: str, lookup: Mapping[str, tuple[str, str]]
) -> tuple[list[tuple[str, str]], list[str]]:
    range_match = _NUMERIC_RANGE_RE.fullmatch(part)
    if range_match is not None:
        lo, hi = int(range_match.group(1)), int(range_match.group(2))
        if hi >= lo and hi - lo <= _MAX_RANGE_EXPAND:
            resolved: list[tuple[str, str]] = []
            unmapped: list[str] = []
            for num in range(lo, hi + 1):
                hit = lookup.get(str(num)) or lookup.get(f"[{num}]")
                if hit is not None:
                    resolved.append(hit)
                else:
                    unmapped.append(f"[{num}]")
            return resolved, unmapped
    hit = lookup.get(part) or lookup.get(f"[{part}]")
    return ([hit], []) if hit is not None else ([], [f"[{part}]"])


def _resolve_bracket_group(
    inner: str, lookup: Mapping[str, tuple[str, str]]
) -> tuple[list[tuple[str, str]], list[str]]:
    raw_token, stripped = f"[{inner}]", inner.strip()
    exact = lookup.get(raw_token) or lookup.get(stripped)
    if exact is not None:
        return [exact], []
    parts = [p.strip() for p in re.split(r"[,;]", stripped) if p.strip()]
    if len(parts) > 1 or _NUMERIC_RANGE_RE.fullmatch(stripped):
        resolved: list[tuple[str, str]] = []
        unmapped: list[str] = []
        for part in parts:
            hits, misses = _expand_numeric_part(part, lookup)
            resolved.extend(hits)
            unmapped.extend(misses)
        return resolved, unmapped
    if _CITATION_LIKE_RE.fullmatch(stripped):
        return [], [raw_token]
    return [], []


def _extract_refs_in_text(
    text: str, lookup: Mapping[str, tuple[str, str]]
) -> tuple[list[tuple[str, str]], list[str]]:
    resolved: list[tuple[str, str]] = []
    unmapped: list[str] = []
    for match in _CITATION_GROUP_RE.finditer(text):
        hits, misses = _resolve_bracket_group(match.group(1), lookup)
        resolved.extend(p for p in hits if p not in resolved)
        unmapped.extend(m for m in misses if m not in unmapped)
    return resolved, unmapped


def _extract_trailing_refs(
    sentence: str, lookup: Mapping[str, tuple[str, str]]
) -> tuple[tuple[tuple[str, str], ...], bool]:
    body = sentence.rstrip()
    while body and body[-1] in _SENTENCE_END_CHARS:
        body = body[:-1]
    body = body.rstrip()
    trailing: list[tuple[str, str]] = []
    has_unmapped = False
    pos = len(body)
    while pos > 0 and body[pos - 1] == "]":
        open_idx = body.rfind("[", 0, pos)
        inner = body[slice(open_idx + 1, pos - 1)] if open_idx != -1 else ""
        if open_idx == -1 or "\n" in inner or not inner.strip():
            break
        hits, misses = _resolve_bracket_group(inner, lookup)
        if not hits and not misses:
            break
        trailing = hits + trailing
        has_unmapped = has_unmapped or bool(misses)
        pos = len(body[:open_idx].rstrip())
    return tuple(dict.fromkeys(trailing)), has_unmapped


def _is_sentence_boundary(text: str, idx: int) -> bool:
    ch = text[idx]
    if ch in "\n。！？；;":
        return True
    if ch not in ".!?":
        return False
    if ch == ".":
        in_mid = 0 < idx < len(text) - 1
        if in_mid and text[idx - 1].isdigit() and text[idx + 1].isdigit():
            return False
        if in_mid and text[idx - 1].isalnum() and text[idx + 1].isalnum():
            return False
        if _ABBREV_RE.search(text[slice(max(0, idx - 12), idx + 1)]):
            return False
    return (
        idx + 1 >= len(text) or text[idx + 1].isspace() or text[idx + 1] == "["
    )


def _split_sentences(
    raw_text: str,
    seg_start: int,
    seg_end: int,
    lookup: Mapping[str, tuple[str, str]],
) -> list[_SentenceSpan]:
    spans: list[tuple[int, int]] = []
    cursor = idx = seg_start
    while idx < seg_end:
        if not _is_sentence_boundary(raw_text, idx):
            idx += 1
            continue
        end = idx + 1
        if raw_text[idx] != "\n":
            while end < seg_end and raw_text[end] == "[":
                close = raw_text.find("]", end, seg_end)
                if close == -1:
                    break
                end = close + 1
        trimmed = _trim_span(raw_text, cursor, end)
        if trimmed is not None:
            spans.append(trimmed)
        cursor = idx = end
    tail = _trim_span(raw_text, cursor, seg_end)
    if tail is not None:
        spans.append(tail)
    return [
        _SentenceSpan(s, e, *(_extract_trailing_refs(raw_text[s:e], lookup)))
        for s, e in spans
    ]


def _clean_claim_text(text: str) -> str:
    cleaned = _CITATION_GROUP_RE.sub("", text)
    cleaned = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned)
    return _MULTI_SPACE_RE.sub(" ", cleaned).strip()


def _has_clause_predicate(text: str) -> bool:
    clean = _clean_claim_text(text)
    return bool(
        _CN_PRED_RE.search(clean)
        or _CN_NEG_RE.search(clean)
        or _EN_KEY_VERB_RE.search(clean)
        or _EN_NEG_RE.search(clean)
        or _EN_COPULA_RE.search(clean)
    )


def _split_clauses_by_matches(
    raw_text: str,
    start: int,
    end: int,
    matches: Sequence[re.Match[str]],
    *,
    require_predicates: bool,
) -> list[tuple[int, int]]:
    sentence = raw_text[start:end]
    parts: list[tuple[int, int]] = []
    cursor = 0
    for match in matches:
        if require_predicates and not (
            _has_clause_predicate(sentence[slice(cursor, match.start())])
            and _has_clause_predicate(sentence[slice(match.end(), None)])
        ):
            continue
        trimmed = _trim_span(raw_text, start + cursor, start + match.start())
        if trimmed is not None:
            parts.append(trimmed)
        cursor = match.end()
    if not parts:
        return [(start, end)]
    tail = _trim_span(raw_text, start + cursor, end)
    return [*parts, tail] if tail is not None else [(start, end)]


def _split_clauses(
    raw_text: str, start: int, end: int
) -> list[tuple[int, int]]:
    sentence = raw_text[start:end]
    en_matches = list(_CLAUSE_SPLIT_EN_RE.finditer(sentence))
    if en_matches:
        return _split_clauses_by_matches(
            raw_text, start, end, en_matches, require_predicates=True
        )
    cn_matches = list(_CLAUSE_SPLIT_CN_RE.finditer(sentence))
    if cn_matches:
        return _split_clauses_by_matches(
            raw_text, start, end, cn_matches, require_predicates=False
        )
    return [(start, end)]


def _polarity_direction_hedge(
    text: str,
) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    clean = _clean_claim_text(text)
    neg = {m.group(0).casefold() for m in _EN_NEG_RE.finditer(clean)}
    neg.update(m.group(0) for m in _CN_NEG_RE.finditer(clean))
    hedge = {m.group(0).casefold() for m in _EN_HEDGE_RE.finditer(clean)}
    hedge.update(m.group(0) for m in _CN_HEDGE_RE.finditer(clean))
    dirs: set[str] = set()
    if _POS_DIR_RE.search(clean):
        dirs.add("pos")
    if _NEG_DIR_RE.search(clean):
        dirs.add("neg")
    return frozenset(neg), frozenset(dirs), frozenset(hedge)


def _numeric_tokens(text: str) -> frozenset[str]:
    clean = _clean_claim_text(text)
    return frozenset(
        re.sub(r"\s+", "", m.group(0).casefold())
        for m in _NUMERIC_RE.finditer(clean)
        if m.group(0).strip()
    )


def _extract_qualifiers(text: str) -> tuple[str, ...]:
    clean = _clean_claim_text(text)
    found = [
        m.group(0).strip().rstrip(".,;")
        for m in _QUALIFIER_EN_RE.finditer(clean)
    ]
    found.extend(
        m.group(0).strip().rstrip("，。；")
        for m in _QUALIFIER_CN_RE.finditer(clean)
    )
    return tuple(sorted(set(found)))


def _canonical_qualifier(value: str) -> str:
    norm = unicodedata.normalize("NFC", value).strip().casefold()
    norm = _QUAL_PREFIX_RE.sub("", norm)
    return _MULTI_SPACE_RE.sub(" ", norm).rstrip(".,;，。；")


def _extract_features(
    text: str, qualifiers: tuple[str, ...] = ()
) -> _SemanticFeatures:
    combined = " ; ".join((text, *qualifiers)) if qualifiers else text
    neg, dirs, hedge = _polarity_direction_hedge(combined)
    quals = frozenset(
        _canonical_qualifier(q)
        for q in (*_extract_qualifiers(text), *qualifiers)
    )
    return _SemanticFeatures(
        neg, dirs, hedge, _numeric_tokens(combined), quals
    )


def _is_key_claim(quote: str, *, has_citation: bool) -> bool:
    clean = _clean_claim_text(quote)
    if not clean or _HEADING_ONLY_RE.fullmatch(clean):
        return False
    return bool(
        has_citation
        or _NUMERIC_RE.search(clean)
        or _EN_NEG_RE.search(clean)
        or _CN_NEG_RE.search(clean)
        or _EN_KEY_VERB_RE.search(clean)
        or _CN_PRED_RE.search(clean)
    )


def _extract_clause_proposal(
    raw_text: str,
    clause: tuple[int, int],
    sent: _SentenceSpan,
    lookup: Mapping[str, tuple[str, str]],
    section_id: str | None,
) -> ClaimProposal | None:
    prefix = _LEADING_DECOR_PREFIX_RE.match(
        raw_text[slice(clause[0], clause[1])]
    )
    start = clause[0] + (prefix.end() if prefix is not None else 0)
    trimmed = _trim_span(raw_text, start, clause[1])
    if trimmed is None:
        return None
    quote = raw_text[slice(trimmed[0], trimmed[1])]
    hits, misses = _extract_refs_in_text(quote, lookup)
    has_cit = bool(
        hits or misses or sent.trailing_refs or sent.trailing_has_unmapped
    )
    claim_text = _clean_claim_text(quote)
    if not claim_text or not _is_key_claim(quote, has_citation=has_cit):
        return None
    return ClaimProposal(
        text=claim_text,
        quote=quote,
        span=TextSpan(trimmed[0], trimmed[1], section_id),
        context=raw_text[slice(sent.start, sent.end)],
        qualifiers=_extract_qualifiers(quote),
    )


def _default_extract_segment(
    segment: ExtractionSegment, answer: FrozenAnswer
) -> list[ClaimProposal]:
    lookup = _build_citation_lookup(answer.raw_citation_map)
    proposals: list[ClaimProposal] = []
    for sent in _split_sentences(
        answer.text, segment.start, segment.end, lookup
    ):
        for clause in _split_clauses(answer.text, sent.start, sent.end):
            prop = _extract_clause_proposal(
                answer.text, clause, sent, lookup, segment.section_id
            )
            if prop is not None:
                proposals.append(prop)
    return proposals


def _check_semantic_preservation(proposal: ClaimProposal) -> None:
    q_feat = _extract_features(proposal.quote)
    t_feat = _extract_features(proposal.text)
    c_feat = _extract_features(proposal.text, proposal.qualifiers)
    invented = (
        not t_feat.neg.issubset(q_feat.neg)
        or not t_feat.direction.issubset(q_feat.direction)
        or not t_feat.numbers.issubset(q_feat.numbers)
    )
    if invented:
        raise _ProposalValidationError("qualifier_or_polarity_dropped")
    if len(_split_clauses(proposal.quote, 0, len(proposal.quote))) <= 1:
        dropped = (
            q_feat.neg != c_feat.neg
            or q_feat.direction != c_feat.direction
            or not q_feat.numbers.issubset(c_feat.numbers)
            or not q_feat.hedge.issubset(c_feat.hedge)
            or not q_feat.qualifiers.issubset(c_feat.qualifiers)
        )
        if dropped:
            raise _ProposalValidationError("qualifier_or_polarity_dropped")


def _bind_citations(
    proposal: ClaimProposal,
    lookup: Mapping[str, tuple[str, str]],
    containing: _SentenceSpan | None,
) -> tuple[OriginalCitationCheck, ...]:
    pairs: list[tuple[str, str]] = []
    if proposal.citation_refs is not None:
        if not isinstance(proposal.citation_refs, (tuple, list)):
            raise _ProposalValidationError("unmapped_explicit_citation")
        for ref in proposal.citation_refs:
            if not isinstance(ref, str) or ref not in lookup:
                raise _ProposalValidationError("unmapped_explicit_citation")
            pairs.append(lookup[ref])
    else:
        hits, misses = _extract_refs_in_text(proposal.quote, lookup)
        if hits or misses:
            pairs.extend(hits)
        elif containing is not None:
            pairs.extend(containing.trailing_refs)
    seen: set[tuple[str, str]] = set()
    checks: list[OriginalCitationCheck] = []
    for cit_ref, doc_id in pairs:
        if (cit_ref, doc_id) in seen:
            continue
        seen.add((cit_ref, doc_id))
        checks.append(
            OriginalCitationCheck(
                citation_ref=cit_ref,
                doc_id=doc_id,
                version=None,
                version_source=None,
                version_byte_length=None,
                accessibility="unattempted",
                inaccessible_reason=None,
                relation=None,
            )
        )
    return tuple(checks)


def _merge_key(text: str, qualifiers: tuple[str, ...]) -> tuple[object, ...]:
    norm_text = unicodedata.normalize("NFC", text).strip().casefold()
    norm_text = _TRAILING_PUNCT_RE.sub(
        "", _MULTI_SPACE_RE.sub(" ", norm_text)
    ).strip()
    neg, dirs, hedge = _polarity_direction_hedge(text)
    quals = tuple(sorted({_canonical_qualifier(q) for q in qualifiers}))
    return (
        norm_text,
        tuple(sorted(neg)),
        tuple(sorted(dirs)),
        tuple(sorted(hedge)),
        tuple(sorted(_numeric_tokens(text))),
        quals,
    )


def _normalize_qualifiers(raw_quals: object) -> tuple[str, ...]:
    if not isinstance(raw_quals, (tuple, list)):
        raise _ProposalValidationError("invalid_qualifier")
    cleaned: list[str] = []
    for qual in raw_quals:
        if not isinstance(qual, str) or not qual.strip() or "\x00" in qual:
            raise _ProposalValidationError("invalid_qualifier")
        cleaned.append(qual.strip())
    return tuple(sorted(set(cleaned)))


def _validate_proposal(
    raw_item: object,
    segment: ExtractionSegment,
    answer: FrozenAnswer,
    lookup: Mapping[str, tuple[str, str]],
    sentences: Sequence[_SentenceSpan],
) -> _ValidatedOccurrence:
    if not isinstance(raw_item, ClaimProposal):
        raise _ProposalValidationError("invalid_proposal_type")
    if (
        not isinstance(raw_item.text, str)
        or not raw_item.text.strip()
        or "\x00" in raw_item.text
    ):
        raise _ProposalValidationError("empty_claim_text")
    if (
        raw_item.start < segment.start
        or raw_item.end > segment.end
        or raw_item.end <= raw_item.start
    ):
        raise _ProposalValidationError("span_out_of_segment")
    actual = answer.text[slice(raw_item.start, raw_item.end)]
    if not isinstance(raw_item.quote, str) or raw_item.quote != actual:
        raise _ProposalValidationError("quote_slice_mismatch")
    if (
        raw_item.section_id is not None
        and raw_item.section_id != segment.section_id
    ):
        raise _ProposalValidationError("section_mismatch")
    if raw_item.context is None:
        context = segment.context
    elif (
        isinstance(raw_item.context, str)
        and raw_item.context
        and raw_item.context in answer.text
    ):
        context = raw_item.context
    else:
        raise _ProposalValidationError("invalid_context")
    quals = _normalize_qualifiers(raw_item.qualifiers)
    span = TextSpan(raw_item.start, raw_item.end, segment.section_id)
    normalized = ClaimProposal(
        text=raw_item.text.strip(),
        quote=raw_item.quote,
        span=span,
        context=context,
        qualifiers=quals,
        citation_refs=raw_item.citation_refs,
    )
    _check_semantic_preservation(normalized)
    containing = next(
        (s for s in sentences if s.start <= span.start and span.end <= s.end),
        None,
    )
    return _ValidatedOccurrence(
        text=normalized.text,
        quote=normalized.quote,
        context=context,
        span=span,
        qualifiers=quals,
        original_citations=_bind_citations(normalized, lookup, containing),
        merge_key=_merge_key(normalized.text, quals),
    )


def _merge_occurrences(
    validated: Sequence[_ValidatedOccurrence],
) -> list[_ClaimGroup]:
    ordered = sorted(
        validated, key=lambda item: (item.span.start, item.span.end)
    )
    groups: dict[tuple[object, ...], _ClaimGroup] = {}
    order: list[tuple[object, ...]] = []
    for idx, item in enumerate(ordered, start=1):
        occ = ClaimOccurrence(
            occurrence_id=f"occ-{idx:03d}",
            quote=item.quote,
            context=item.context,
            start=item.span.start,
            end=item.span.end,
            section_id=item.span.section_id,
            candidate_locators=(),
            original_citations=item.original_citations,
        )
        if item.merge_key not in groups:
            cid = f"claim-{len(order) + 1:03d}"
            groups[item.merge_key] = (cid, item.text, item.qualifiers, [occ])
            order.append(item.merge_key)
        else:
            groups[item.merge_key][3].append(occ)
    return [groups[key] for key in order]


def _quote_match_spans(
    raw_text: str, quotes: tuple[str, ...]
) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for quote in quotes:
        search_from = 0
        while (pos := raw_text.find(quote, search_from)) != -1:
            spans.append((pos, pos + len(quote)))
            search_from = pos + 1
    return spans


def _select_occurrence_ids(
    groups: Sequence[_ClaimGroup],
    raw_text: str,
    targets: VerificationTargets | None,
) -> set[str]:
    if targets is None:
        return {occ.occurrence_id for _, _, _, occs in groups for occ in occs}
    sec_set = set(targets.section_ids)
    claim_set = set(targets.claim_ids)
    q_spans = _quote_match_spans(raw_text, targets.quotes)
    selected: set[str] = set()
    for claim_id, _, _, occs in groups:
        if claim_set and claim_id not in claim_set:
            continue
        for occ in occs:
            if sec_set and occ.section_id not in sec_set:
                continue
            if targets.quotes and not any(
                occ.start < sp_end and sp_start < occ.end
                for sp_start, sp_end in q_spans
            ):
                continue
            selected.add(occ.occurrence_id)
    return selected


def _apply_scope(
    groups: Sequence[_ClaimGroup],
    raw_text: str,
    plan: VerificationPlan,
) -> tuple[tuple[ClaimInventoryItem, ...], tuple[str, ...]]:
    targets = plan.targets if plan.mode == "selected" else None
    selected_set = _select_occurrence_ids(groups, raw_text, targets)
    claims = tuple(
        ClaimInventoryItem(
            claim_id=cid,
            text=text,
            qualifiers=qualifiers,
            in_target_scope=(
                in_scope := any(o.occurrence_id in selected_set for o in occs)
            ),
            scope_status="in_scope" if in_scope else "out_of_scope",
            check_status="not_requested" if in_scope else "out_of_scope",
            has_conflict=False,
            incomplete_reason=None,
            occurrences=tuple(occs),
        )
        for cid, text, qualifiers, occs in groups
    )
    all_occs = sorted(
        (occ for _, _, _, occs in groups for occ in occs),
        key=lambda occ: (occ.start, occ.end),
    )
    selected = tuple(
        o.occurrence_id for o in all_occs if o.occurrence_id in selected_set
    )
    return claims, selected


async def _invoke_extractor(
    extractor: SegmentClaimExtractor,
    segment: ExtractionSegment,
    answer: FrozenAnswer,
) -> Sequence[ClaimProposal]:
    try:
        return await extractor(segment, answer)
    except Exception as exc:
        raise _ProposalValidationError(
            f"extractor_error:{type(exc).__name__}"
        ) from exc


async def _run_segment(
    segment: ExtractionSegment,
    answer: FrozenAnswer,
    lookup: Mapping[str, tuple[str, str]],
    extractor: SegmentClaimExtractor | None,
) -> tuple[list[_ValidatedOccurrence], SegmentResult]:
    _, unmapped_refs = _extract_refs_in_text(segment.text, lookup)
    sentences = _split_sentences(
        answer.text, segment.start, segment.end, lookup
    )
    accepted: list[_ValidatedOccurrence] = []
    reason: str | None = None
    try:
        raw_proposals = (
            _default_extract_segment(segment, answer)
            if extractor is None
            else await _invoke_extractor(extractor, segment, answer)
        )
        if not isinstance(raw_proposals, Sequence) or isinstance(
            raw_proposals, (str, bytes)
        ):
            raise _ProposalValidationError("invalid_proposal_type")
        accepted = [
            _validate_proposal(item, segment, answer, lookup, sentences)
            for item in raw_proposals
        ]
    except _ProposalValidationError as exc:
        accepted = []
        reason = exc.reason_code
    status: SegmentStatus = "failed" if reason is not None else "completed"
    return accepted, SegmentResult(
        segment_id=segment.segment_id,
        status=status,
        span=segment.span,
        claim_count=len(accepted),
        failure_reason=reason,
        unmapped_citation_refs=tuple(unmapped_refs),
    )


async def _run_all_segments(
    segments: Sequence[ExtractionSegment],
    answer: FrozenAnswer,
    lookup: Mapping[str, tuple[str, str]],
    extractor: SegmentClaimExtractor | None,
) -> tuple[list[_ValidatedOccurrence], tuple[SegmentResult, ...]]:
    all_validated: list[_ValidatedOccurrence] = []
    results: list[SegmentResult] = []
    for segment in segments:
        accepted, seg_result = await _run_segment(
            segment, answer, lookup, extractor
        )
        all_validated.extend(accepted)
        results.append(seg_result)
    return all_validated, tuple(results)


async def extract_inventory(
    answer: FrozenAnswer,
    plan: VerificationPlan,
    *,
    extractor: SegmentClaimExtractor | None = None,
) -> Inventory:
    """Extract atomic claims and exact code-point occurrences for ``answer``.

    Slices operate strictly on raw ``answer.text`` without citation removal,
    whitespace folding, or Unicode normalization. When ``plan.mode`` is
    ``"selected"``, E3 scoping filters occurrences first under any specified
    ``section_ids`` and ``quotes`` (and intersects with ``claim_ids`` when
    present); claims outside target scope remain in ``claims`` marked
    ``out_of_scope``.

    ``inventory_status == "complete"`` certifies processing traversal
    completeness across every segment, not 100% semantic recall.

    Args:
        answer: Frozen visible answer snapshot with raw UTF-8 SHA-256 digest.
        plan: Locked verification plan defining target scope.
        extractor: Optional async segment extractor proposing raw claims.

    Returns:
        Immutable ``Inventory`` with validated claims, segment outcomes, and
        selected occurrence IDs.
    """
    segments, spans_valid = _build_segments(answer.text, answer.section_spans)
    if not spans_valid:
        return Inventory(
            inventory_status="incomplete",
            incomplete_reason="invalid_section_spans",
        )
    lookup = _build_citation_lookup(answer.raw_citation_map)
    all_validated, seg_results = await _run_all_segments(
        segments, answer, lookup, extractor
    )
    claims, selected_ids = _apply_scope(
        _merge_occurrences(all_validated), answer.text, plan
    )
    failed_count = sum(1 for seg in seg_results if seg.status == "failed")
    status: InternalInventoryStatus = (
        "incomplete" if failed_count else "complete"
    )
    reason = (
        f"{failed_count}_of_{len(seg_results)}_segments_failed"
        if failed_count
        else None
    )
    return Inventory(
        inventory_status=status,
        claims=claims,
        segment_results=seg_results,
        incomplete_reason=reason,
        selected_occurrence_ids=selected_ids,
    )
