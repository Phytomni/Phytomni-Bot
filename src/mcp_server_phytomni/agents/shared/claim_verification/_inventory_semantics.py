# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Internal semantic feature, prefix, numeric, and preservation helpers."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from .types import ClaimProposal

CITATION_GROUP_RE: Final[re.Pattern[str]] = re.compile(
    r"\[([^\[\]\n]{1,64})\]"
)
DOC_PREFIX_ITEM_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:document|doc)[:\s]*(\d+)$",
    re.IGNORECASE,
)
SUP_CITATION_RE: Final[re.Pattern[str]] = re.compile(
    r"<sup(?:\s[^>]*)?>(\d+(?:\s*[-–]\s*\d+)?"
    r"(?:\s*,\s*\d+(?:\s*[-–]\s*\d+)?)*)</sup>",
    re.IGNORECASE,
)
NUMERIC_RANGE_RE: Final[re.Pattern[str]] = re.compile(
    r"^(\d+)\s*[-–]\s*(\d+)$"
)
CITATION_LIKE_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:\d+(?:\s*[-–,;]\s*\d+)*"
    r"|[A-Za-z][A-Za-z0-9_.:-]{0,31}\d{4}[a-z]?)$"
)
_BULLET_PREFIX_CHARS: Final[frozenset[str]] = frozenset("-*•·◦▪▸▹‣")
_PICTOGRAM_JOINERS: Final[frozenset[str]] = frozenset(
    {"\ufe0e", "\ufe0f", "\u200d"}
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
    r"(?:\bp\s*[<>≤≥=]\s*\d+(?:\.\d+)?(?:e[+-]?\d+)?(?![A-Za-z]))"
    r"|(?:(?<![A-Za-z0-9_])(?:[<>≤≥~]\s*)?[-−+]?\d+(?:\.\d+)?"
    r"(?:e[+-]?\d+)?(?:\s*(?:%|°c(?![A-Za-z])|℃"
    r"|(?:mg/kg|mg|kg|g|ml|mm|cm|-fold|fold)(?![A-Za-z])))?)",
    re.IGNORECASE,
)
_QUALIFIER_EN_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:under\s+(?:(?:severe|mild|moderate|acute|chronic|high|low)\s+)?"
    r"[A-Za-z][A-Za-z0-9-]*(?:\s+(?:stress|conditions?|trials?|treatment))?"
    r"|in\s+(?:field\s+trials?|greenhouse|vitro|vivo|seedlings?|roots?"
    r"|leaves?|panicles?"
    r"|\d+(?:\.\d+)?\s*(?:h|hr|hours?|days?|weeks?|months?))"
    r"|at\s+\d+(?:\.\d+)?\s*(?:°c|℃|k|m|mm|%|h|hr|hours?|days?|weeks?"
    r"|months?)"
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
_PREP_LEAD_RE: Final[re.Pattern[str]] = re.compile(
    r"^(compared\s+(?:with|to)|under|in|at)\s+(.+)$",
    re.IGNORECASE,
)
_TOKEN_RE: Final[re.Pattern[str]] = re.compile(
    r"[A-Za-z0-9_%°℃+-]+|[\u4e00-\u9fff]"
)
_OVERLAP_STOP_TOKENS: Final[frozenset[str]] = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "not",
        "no",
        "does",
        "do",
        "did",
        "may",
        "might",
        "could",
        "under",
        "in",
        "at",
        "by",
        "with",
        "to",
        "of",
        "for",
        "and",
        "but",
    }
)


@dataclass(frozen=True, slots=True)
class SemanticFeatures:
    """Extracted polarity, direction, hedge, numeric, and qualifier sets."""

    neg: frozenset[str]
    direction: frozenset[str]
    hedge: frozenset[str]
    numbers: frozenset[str]
    qualifiers: frozenset[str]


class ProposalValidationError(ValueError):
    """Controlled validation failure without leaking private payloads."""

    def __init__(self, reason_code: str) -> None:
        super().__init__(reason_code)
        self.reason_code = reason_code


def trim_span(text: str, start: int, end: int) -> tuple[int, int] | None:
    """Trim outer whitespace while keeping raw code-point indices exact."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return (start, end) if start < end else None


def trim_decorative_prefix(raw_text: str, start: int, end: int) -> int:
    """Skip only unambiguous bullet markers or standalone bare pictographs.

    Never strips Markdown emphasis (``**gene**``), signed numbers (``-5°C``),
    math comparators (``>2-fold``), bracketed tags (``[WT]``), quotes, or
    pictograph-adjacent word/CJK qualifiers (``🌾水稻``).
    """
    if start >= end:
        return start
    if raw_text[start] in _BULLET_PREFIX_CHARS:
        if start + 1 < end and raw_text[start + 1] in (" ", "\t"):
            pos = start + 1
            while pos < end and raw_text[pos] in (" ", "\t"):
                pos += 1
            return pos
        return start
    pos = start
    while pos < end and (
        unicodedata.category(raw_text[pos]) == "So"
        or raw_text[pos] in _PICTOGRAM_JOINERS
    ):
        pos += 1
    if start < pos < end and raw_text[pos] in (" ", "\t"):
        while pos < end and raw_text[pos] in (" ", "\t"):
            pos += 1
        return pos
    return start


def _is_citation_bracket(
    inner: str, known_refs: frozenset[str] = frozenset()
) -> bool:
    stripped = inner.strip()
    if not stripped:
        return False
    if f"[{inner}]" in known_refs or stripped in known_refs:
        return True
    if CITATION_LIKE_RE.fullmatch(stripped) or DOC_PREFIX_ITEM_RE.fullmatch(
        stripped
    ):
        return True
    parts = [p.strip() for p in re.split(r"[,;]", stripped) if p.strip()]
    return len(parts) > 1 and all(
        NUMERIC_RANGE_RE.fullmatch(part)
        or CITATION_LIKE_RE.fullmatch(part)
        or DOC_PREFIX_ITEM_RE.fullmatch(part)
        for part in parts
    )


def clean_claim_text(
    text: str, known_refs: frozenset[str] = frozenset()
) -> str:
    """Remove only citation-like bracket groups for claim prose/analysis."""

    def _replace(match: re.Match[str]) -> str:
        if _is_citation_bracket(match.group(1), known_refs):
            return ""
        return match.group(0)

    cleaned = CITATION_GROUP_RE.sub(_replace, text)
    cleaned = SUP_CITATION_RE.sub("", cleaned)
    cleaned = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned)
    return _MULTI_SPACE_RE.sub(" ", cleaned).strip()


def has_clause_predicate(text: str) -> bool:
    """Return whether ``text`` contains a Chinese or English predicate."""
    clean = clean_claim_text(text)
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
    sentence = raw_text[slice(start, end)]
    parts: list[tuple[int, int]] = []
    cursor = 0
    for match in matches:
        if require_predicates and not (
            has_clause_predicate(sentence[slice(cursor, match.start())])
            and has_clause_predicate(sentence[slice(match.end(), None)])
        ):
            continue
        trimmed = trim_span(raw_text, start + cursor, start + match.start())
        if trimmed is not None:
            parts.append(trimmed)
        cursor = match.end()
    if not parts:
        return [(start, end)]
    tail = trim_span(raw_text, start + cursor, end)
    return [*parts, tail] if tail is not None else [(start, end)]


def split_clauses(
    raw_text: str, start: int, end: int
) -> list[tuple[int, int]]:
    """Split a sentence span into atomic clause spans preserving offsets."""
    sentence = raw_text[slice(start, end)]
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


def polarity_direction_hedge(
    text: str,
    known_refs: frozenset[str] = frozenset(),
) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    """Extract normalized negation, direction, and hedge markers."""
    clean = clean_claim_text(text, known_refs)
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


def numeric_tokens(
    text: str,
    known_refs: frozenset[str] = frozenset(),
) -> frozenset[str]:
    """Extract signed numeric/unit literals with ASCII right boundaries."""
    clean = clean_claim_text(text, known_refs)
    hits: set[str] = set()
    for match in _NUMERIC_RE.finditer(clean):
        norm = re.sub(r"\s+", "", match.group(0).casefold()).replace("−", "-")
        if norm:
            hits.add(norm)
    return frozenset(hits)


def extract_qualifiers(
    text: str,
    known_refs: frozenset[str] = frozenset(),
) -> tuple[str, ...]:
    """Extract condition, temporal, baseline, and p-value qualifier spans."""
    clean = clean_claim_text(text, known_refs)
    found = [
        m.group(0).strip().rstrip(".,;")
        for m in _QUALIFIER_EN_RE.finditer(clean)
    ]
    found.extend(
        m.group(0).strip().rstrip("，。；")
        for m in _QUALIFIER_CN_RE.finditer(clean)
    )
    return tuple(sorted(set(found)))


def canonical_qualifier(value: str) -> str:
    """Normalize case/spaces for qualifiers without stripping prepositions."""
    norm = unicodedata.normalize("NFC", value).strip().casefold()
    norm = norm.replace("−", "-")
    return _MULTI_SPACE_RE.sub(" ", norm).rstrip(".,;，。；")


def _phrase_contained(needle: str, haystack: str) -> bool:
    if not needle or not haystack:
        return False
    pattern = rf"(?<![A-Za-z0-9]){re.escape(needle)}(?![A-Za-z0-9])"
    if re.search(pattern, haystack):
        return True
    prep_match = _PREP_LEAD_RE.fullmatch(needle)
    if prep_match is None:
        return False
    prep, body = prep_match.group(1), prep_match.group(2)
    prep_pat = (
        rf"(?<![A-Za-z0-9]){re.escape(prep)}(?![A-Za-z0-9])"
        r"\s+([^,;:!?，。；：！？]+)"
    )
    for found in re.finditer(prep_pat, haystack):
        tail = found.group(1)
        body_tokens = body.split()
        pos = 0
        matched_all = True
        for tok in body_tokens:
            tok_pat = rf"(?<![A-Za-z0-9]){re.escape(tok)}(?![A-Za-z0-9])"
            hit = re.search(tok_pat, tail[slice(pos, None)])
            if hit is None:
                matched_all = False
                break
            pos += hit.end()
        if matched_all:
            return True
    return False


def qualifier_is_covered(qual: str, targets: Sequence[str]) -> bool:
    """Return whether ``qual`` is preserved inside any normalized target."""
    canon_q = canonical_qualifier(qual)
    return any(
        _phrase_contained(canon_q, canonical_qualifier(tgt)) for tgt in targets
    )


def extract_features(
    text: str,
    qualifiers: tuple[str, ...] = (),
    *,
    known_refs: frozenset[str] = frozenset(),
) -> SemanticFeatures:
    """Extract semantic comparison sets from ``text`` and ``qualifiers``."""
    combined = " ; ".join((text, *qualifiers)) if qualifiers else text
    neg, dirs, hedge = polarity_direction_hedge(combined, known_refs)
    quals = frozenset(
        canonical_qualifier(q)
        for q in (*extract_qualifiers(text, known_refs), *qualifiers)
    )
    return SemanticFeatures(
        neg, dirs, hedge, numeric_tokens(combined, known_refs), quals
    )


def is_key_claim(
    quote: str,
    *,
    has_citation: bool,
    known_refs: frozenset[str] = frozenset(),
) -> bool:
    """Return whether a clause represents a verifiable key claim (D03)."""
    clean = clean_claim_text(quote, known_refs)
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


def _content_tokens(
    text: str,
    known_refs: frozenset[str] = frozenset(),
) -> set[str]:
    clean = clean_claim_text(text, known_refs).casefold()
    return {
        tok
        for tok in _TOKEN_RE.findall(clean)
        if tok not in _OVERLAP_STOP_TOKENS
    }


def _select_source_clause(
    proposal: ClaimProposal,
    known_refs: frozenset[str] = frozenset(),
) -> str:
    clauses = split_clauses(proposal.quote, 0, len(proposal.quote))
    if len(clauses) <= 1:
        return proposal.quote
    claim_tokens = _content_tokens(
        " ".join((proposal.text, *proposal.qualifiers)), known_refs
    )
    scored: list[tuple[int, str]] = []
    for c_start, c_end in clauses:
        clause_text = proposal.quote[slice(c_start, c_end)]
        overlap = len(claim_tokens & _content_tokens(clause_text, known_refs))
        scored.append((overlap, clause_text))
    scored.sort(key=lambda item: item[0], reverse=True)
    if scored[0][0] == 0 or (len(scored) > 1 and scored[0][0] == scored[1][0]):
        raise ProposalValidationError("qualifier_or_polarity_dropped")
    return scored[0][1]


def check_semantic_preservation(
    proposal: ClaimProposal,
    *,
    known_refs: frozenset[str] = frozenset(),
) -> None:
    """Validate polarity, direction, hedges, numbers, and qualifiers.

    Prevents hiding negation or direction inside ``qualifiers``, inventing
    hedges or ungrounded qualifiers, or bypassing checks with a multi-clause
    ``quote``. Truthful longer model qualifiers grounded in the source clause
    or validated outside context are accepted.
    """
    source_clause = _select_source_clause(proposal, known_refs)
    outside_ctx = (
        proposal.context.replace(proposal.quote, " ", 1)
        if proposal.context is not None and proposal.quote in proposal.context
        else ""
    )
    s_feat = extract_features(source_clause, known_refs=known_refs)
    t_feat = extract_features(proposal.text, known_refs=known_refs)
    c_feat = extract_features(
        proposal.text, proposal.qualifiers, known_refs=known_refs
    )

    polarity_mismatch = (
        t_feat.neg != s_feat.neg
        or not c_feat.neg.issubset(s_feat.neg)
        or t_feat.direction != s_feat.direction
        or not c_feat.direction.issubset(s_feat.direction)
    )
    hedge_or_num_mismatch = (
        t_feat.hedge != s_feat.hedge
        or not c_feat.hedge.issubset(s_feat.hedge)
        or c_feat.numbers != s_feat.numbers
    )
    if polarity_mismatch or hedge_or_num_mismatch:
        raise ProposalValidationError("qualifier_or_polarity_dropped")

    claim_targets = (proposal.text, *proposal.qualifiers)
    for source_qual in extract_qualifiers(source_clause, known_refs):
        if not qualifier_is_covered(source_qual, claim_targets):
            raise ProposalValidationError("qualifier_or_polarity_dropped")

    for text_qual in extract_qualifiers(proposal.text, known_refs):
        if not qualifier_is_covered(text_qual, (source_clause,)):
            raise ProposalValidationError("qualifier_or_polarity_dropped")

    grounding = (
        (source_clause, outside_ctx) if outside_ctx else (source_clause,)
    )
    for explicit_qual in proposal.qualifiers:
        if not qualifier_is_covered(explicit_qual, grounding):
            raise ProposalValidationError("qualifier_or_polarity_dropped")


def merge_key(text: str, qualifiers: tuple[str, ...]) -> tuple[object, ...]:
    """Build a conservative D16 merge key preserving key distinctions."""
    norm_text = unicodedata.normalize("NFC", text).strip().casefold()
    norm_text = _TRAILING_PUNCT_RE.sub(
        "", _MULTI_SPACE_RE.sub(" ", norm_text)
    ).strip()
    neg, dirs, hedge = polarity_direction_hedge(text)
    quals = tuple(sorted({canonical_qualifier(q) for q in qualifiers}))
    return (
        norm_text,
        tuple(sorted(neg)),
        tuple(sorted(dirs)),
        tuple(sorted(hedge)),
        tuple(sorted(numeric_tokens(text))),
        quals,
    )
