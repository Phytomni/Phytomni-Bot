# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Verification intent parsing, BriefGene ID guard, and plan locking."""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Final

from pydantic import ValidationError

from ....contracts.canonical_json import canonical_sha256
from ....contracts.claim_evidence import (
    ID_PATTERN,
    VerificationRequest,
    VerificationTargets,
)
from .types import (
    AccessContext,
    AdmissionOptions,
    ClarificationReasonCode,
    PlanLock,
    VerificationAgent,
    VerificationMode,
    VerificationPlan,
    VerificationScope,
)

_ID_RE: Final[re.Pattern[str]] = re.compile(ID_PATTERN)
_SAFE_AGENT_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z0-9_]{1,40}$")
_AGENT_ALIASES: Final[dict[str, VerificationAgent]] = {
    "review": "review",
    "reviewagent": "review",
    "review_agent": "review",
    "knowledge": "knowledge",
    "knowledgeagent": "knowledge",
    "knowledge_agent": "knowledge",
    "brief_gene": "brief_gene",
    "briefgene": "brief_gene",
    "briefgeneagent": "brief_gene",
    "brief_gene_agent": "brief_gene",
}

_SECTION_NAME_MAP: Final[dict[str, str]] = {
    "摘要": "abstract",
    "abstract": "abstract",
    "引言": "introduction",
    "简介": "introduction",
    "背景": "introduction",
    "introduction": "introduction",
    "intro": "introduction",
    "实验方法": "methods",
    "方法": "methods",
    "methods": "methods",
    "method": "methods",
    "结果": "results",
    "results": "results",
    "result": "results",
    "讨论": "discussion",
    "discussion": "discussion",
    "结论": "conclusion",
    "conclusions": "conclusion",
    "conclusion": "conclusion",
    "总结": "summary",
    "summary": "summary",
}

_NEGATED_VERIFY_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:不要|不用|无需|不必|跳过|取消)(?:进行)?(?:核验|核查|验证|复核)"
    r"|\b(?:do\s+not|don't|skip|without|no)\s+"
    r"(?:verify|verification|fact[- ]?check|recheck)\b",
    re.IGNORECASE,
)
_RECHECK_CUE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:重新核验|重新核查|复核|\brecheck\b)"
    r"(?:\s*(?:record|id|记录|编号)?\s*[:#]?\s*"
    r"([A-Za-z0-9][A-Za-z0-9._:-]{0,127}))?",
    re.IGNORECASE,
)
_EXTRA_RECHECK_ID_RE: Final[re.Pattern[str]] = re.compile(
    r"^\s*(?:和|以及|及|与|or|and|[,，、])\s*"
    r"(?=[A-Za-z0-9._:-]*[0-9._:-])"
    r"([A-Za-z0-9][A-Za-z0-9._:-]{0,127})",
    re.IGNORECASE,
)
_VERIFY_CUE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:核验|核查|\bverify\b|\bfact[- ]?check\b)",
    re.IGNORECASE,
)
_SUPPLEMENT_CN_ATOM: Final[str] = (
    r"补充外部文献|补充检索|补充文献|补检|补查|检索新文献"
)
_SUPPLEMENT_EN_ATOM: Final[str] = (
    r"supplement(?:al|ary)?(?:\s+(?:search|retrieval|literature|papers?))?"
    r"|additional\s+(?:papers?|sources?|literature|retrieval|search)"
    r"|retriev(?:e|ing)\s+additional\s+"
    r"(?:papers?|sources?|literature)"
)
_POSITIVE_SUPPLEMENT_RE: Final[re.Pattern[str]] = re.compile(
    rf"(?:{_SUPPLEMENT_CN_ATOM})|\b(?:{_SUPPLEMENT_EN_ATOM})\b",
    re.IGNORECASE,
)
_NEGATED_SUPPLEMENT_RE: Final[re.Pattern[str]] = re.compile(
    rf"(?:不|不要|无需|不用|不必|禁止|免|无)(?:要|再)?(?:做|进行)?"
    rf"(?:{_SUPPLEMENT_CN_ATOM})"
    r"|仅核验已有证据"
    rf"|\b(?:without|no|don't|do\s+not|skip|avoid)\s+"
    rf"(?:(?:do|doing|perform|performing|run|running)\s+)?"
    rf"(?:{_SUPPLEMENT_EN_ATOM})\b"
    r"|\bonly\s+existing\s+evidence\b",
    re.IGNORECASE,
)
_BROAD_ALL_PHRASE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:全部|所有|全文|整篇)(?:的)?"
    r"(?:关键事实|结论|结果|摘要|内容|陈述|事实|总结)"
    r"|\b(?:full\s+answer(?:\s+summary)?|entire\s+(?:answer|summary)"
    r"|all\s+(?:conclusions?|results?|findings?|claims?|statements?|summary))"
    r"\b",
    re.IGNORECASE,
)
_ALL_SCOPE_RE: Final[re.Pattern[str]] = re.compile(
    r"全部|所有|全文|\ball(?:\s+claims?)?\b|\bentire\b|\bfull\s+answer\b",
    re.IGNORECASE,
)
_EMPTY_SELECTED_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:只|仅)?(?:核验|核查)?(?:这)?一部分"
    r"|仅核验部分|选定内容|部分结论"
    r"|\bverify\s+selected\b|\bverify\s+(?:only\s+)?this\s+part\b"
    r"|\bverify\s+some\s+claims?\b",
    re.IGNORECASE,
)
_AMBIGUOUS_REF_RE: Final[re.Pattern[str]] = re.compile(
    r"上述内容|上述结论|刚才提到的|这一条|这些"
    r"|\b(?:that\s+(?:one|claim)|those\s+claims|above)\b",
    re.IGNORECASE,
)
_DANGLING_TARGET_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:(?:章节|sections?|事实|claims?)\s*[:#]?\s*(?:$|[,，。;；!！?？]))",
    re.IGNORECASE,
)
_QUOTED_TARGET_RE: Final[re.Pattern[str]] = re.compile(
    r"“([^”]*)”|\"([^\"]*)\"|`([^`]*)`"
    r"|(?<![A-Za-z0-9])'([^'\n]*)'(?![A-Za-z0-9])"
)
_LIST_SEP_RE: Final[re.Pattern[str]] = re.compile(
    r"\s*(?:[,，、]|和|以及|及|与|\band\b)\s*",
    re.IGNORECASE,
)
_EN_STOP_WORDS: Final[frozenset[str]] = (
    frozenset({"a", "an", "the", "my", "our", "their", "it", "is", "are"})
    | frozenset({"about", "above", "at", "below", "by", "for", "from", "here"})
    | frozenset({"in", "into", "of", "on", "to", "with", "without", "as"})
    | frozenset({"all", "and", "not", "only", "or", "some", "selected"})
    | frozenset({"that", "these", "this", "those"})
    | frozenset({"claim", "claims", "section", "sections"})
    | frozenset({"check", "recheck", "supplement", "supplemental", "verify"})
)
_TARGET_ID_TOKEN: Final[str] = (
    r"(?!(?:claims?|sections?)(?![A-Za-z0-9._:-]))"
    r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}"
)
_EXPLICIT_SECTION_LIST_RE: Final[re.Pattern[str]] = re.compile(
    rf"(?:章节|sections?)\s*[:#]?\s*"
    rf"({_TARGET_ID_TOKEN}"
    rf"(?:\s*(?:[,，、]|和|以及|及|与|\band\b)\s*{_TARGET_ID_TOKEN})*)",
    re.IGNORECASE,
)
_SECTION_TERM_RE: Final[re.Pattern[str]] = re.compile(
    r"(实验方法|摘要|引言|简介|背景|方法|结果|讨论|结论|总结"
    r"|\b(?:abstract|introduction|intro|methods?|results?"
    r"|discussion|conclusions?|summary)\b)",
    re.IGNORECASE,
)
_CLAIM_LIST_RE: Final[re.Pattern[str]] = re.compile(
    rf"(?:事实|claims?)\s*[:#]?\s*"
    rf"({_TARGET_ID_TOKEN}"
    rf"(?:\s*(?:[,，、]|和|以及|及|与|\band\b)\s*{_TARGET_ID_TOKEN})*)",
    re.IGNORECASE,
)
_EMBEDDED_GENE_OPTION_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:--|[:_.-](?:verify|verification|recheck|supplement)(?:$|[:_.-]))",
    re.IGNORECASE,
)

type _ParsedRequest = tuple[
    str,
    VerificationMode | None,
    VerificationTargets | None,
    bool | None,
    str | None,
]


class ClarificationRequiredError(ValueError):
    """Raised when verification scope or options conflict or are ambiguous."""

    def __init__(
        self,
        reason_code: ClarificationReasonCode,
        message: str,
    ) -> None:
        super().__init__(message)
        self.reason_code: ClarificationReasonCode = reason_code
        self.message: str = message


ClarificationRequired = ClarificationRequiredError


def normalize_agent(agent: str) -> VerificationAgent:
    """Normalize supported agent labels or reject unsupported parent agents."""
    if not isinstance(agent, str):
        raise ValueError("agent must be a string")
    key = agent.strip().lower()
    canonical = _AGENT_ALIASES.get(key)
    if canonical is not None:
        return canonical
    safe_label = key if _SAFE_AGENT_RE.fullmatch(key) else "<invalid>"
    raise ValueError(f"unsupported verification agent: {safe_label}")


def sanitize_brief_gene_identifier(
    gene_id: str,
    option: VerificationRequest | None,
) -> str:
    """Validate that BriefGene input stays one clean gene identifier.

    Verification options travel out-of-band and are never concatenated into
    the returned gene identifier.
    """
    _validate_request_type(option, "option")
    if not isinstance(gene_id, str):
        raise ClarificationRequiredError(
            "invalid_brief_gene_identifier",
            "BriefGene identifier must be a single identifier string",
        )
    cleaned = gene_id.strip()
    if (
        not cleaned
        or not _ID_RE.fullmatch(cleaned)
        or _EMBEDDED_GENE_OPTION_RE.search(cleaned)
    ):
        raise ClarificationRequiredError(
            "invalid_brief_gene_identifier",
            "BriefGene identifier must not embed verification options",
        )
    return cleaned


def _extract_supplement_directive(text: str) -> bool | None:
    has_neg = _NEGATED_SUPPLEMENT_RE.search(text) is not None
    masked = _NEGATED_SUPPLEMENT_RE.sub(" ", text)
    has_pos = _POSITIVE_SUPPLEMENT_RE.search(masked) is not None
    if has_pos and has_neg:
        raise ClarificationRequiredError(
            "conflicting_supplement",
            "query both requests and forbids supplemental retrieval",
        )
    if has_pos:
        return True
    if has_neg:
        return False
    return None


def _extract_and_mask_quotes(
    text: str,
) -> tuple[tuple[str, ...], bool, str]:
    quotes: list[str] = []
    has_empty = False
    chunks: list[str] = []
    cursor = 0
    for match in _QUOTED_TARGET_RE.finditer(text):
        start, end = match.span()
        chunks.append(text[cursor:start])
        chunks.append(" ")
        cursor = end
        raw = next(g for g in match.groups() if g is not None)
        if not raw.strip():
            has_empty = True
        else:
            quotes.append(raw)
    chunks.append(text[cursor:])
    return (tuple(sorted(set(quotes))), has_empty, "".join(chunks))


def _extract_id_list(
    text: str,
    pattern: re.Pattern[str],
    *,
    reject_sections: bool = False,
) -> list[str]:
    result: list[str] = []
    for match in pattern.finditer(text):
        for token in _LIST_SEP_RE.split(match.group(1)):
            lowered = token.lower()
            if not token or lowered in _EN_STOP_WORDS:
                break
            if reject_sections and lowered in _SECTION_NAME_MAP:
                break
            if _ID_RE.fullmatch(token):
                result.append(token)
    return result


def _extract_targets(
    scope_text: str, quotes: tuple[str, ...]
) -> VerificationTargets | None:
    sections = _extract_id_list(scope_text, _EXPLICIT_SECTION_LIST_RE)
    for match in _SECTION_TERM_RE.finditer(scope_text):
        mapped = _SECTION_NAME_MAP.get(match.group(1).lower())
        if mapped is not None:
            sections.append(mapped)
    claims = _extract_id_list(scope_text, _CLAIM_LIST_RE, reject_sections=True)
    if not (sections or quotes or claims):
        return None
    return VerificationTargets(
        section_ids=tuple(sorted(set(sections))),
        quotes=quotes,
        claim_ids=tuple(sorted(set(claims))),
    )


def _extract_recheck_request(
    masked_text: str,
) -> tuple[VerificationRequest | None, str]:
    matches = list(_RECHECK_CUE_RE.finditer(masked_text))
    if not matches:
        return None, masked_text
    if len(matches) > 1:
        raise ClarificationRequiredError(
            "conflicting_recheck",
            "recheck request must reference exactly one verification_id",
        )
    match = matches[0]
    recheck_id = match.group(1)
    if not recheck_id or not _ID_RE.fullmatch(recheck_id):
        raise ClarificationRequiredError(
            "ambiguous_scope",
            "recheck request requires a concrete parent verification_id",
        )
    start, end = match.span()
    if _EXTRA_RECHECK_ID_RE.match(masked_text[end:]):
        raise ClarificationRequiredError(
            "conflicting_recheck",
            "recheck request must not specify multiple verification_ids",
        )
    remainder = f"{masked_text[:start]} {masked_text[end:]}"
    return (
        VerificationRequest(request_kind="recheck", recheck_of=recheck_id),
        remainder,
    )


def _validate_recheck_remainder(
    remainder: str,
    quotes: tuple[str, ...],
    has_empty_quote: bool,
    has_verify: bool,
) -> None:
    has_broad_all = _BROAD_ALL_PHRASE_RE.search(remainder) is not None
    scope_text = _BROAD_ALL_PHRASE_RE.sub(" ", remainder)
    has_supp = _extract_supplement_directive(remainder) is not None
    has_targets = _extract_targets(scope_text, quotes) is not None
    has_extra_scope = (
        has_broad_all
        or has_targets
        or has_empty_quote
        or _ALL_SCOPE_RE.search(scope_text) is not None
        or _EMPTY_SELECTED_RE.search(scope_text) is not None
        or _AMBIGUOUS_REF_RE.search(scope_text) is not None
        or _DANGLING_TARGET_RE.search(scope_text) is not None
    )
    if has_verify or has_supp or has_extra_scope:
        raise ClarificationRequiredError(
            "conflicting_recheck",
            "recheck request cannot be combined with scope or supplement",
        )


def _resolve_initial_intent(
    remainder: str,
    quotes: tuple[str, ...],
    has_empty_quote: bool,
) -> VerificationRequest:
    if has_empty_quote:
        raise ClarificationRequiredError(
            "empty_scope",
            "quoted verification target must not be blank",
        )
    supplement = _extract_supplement_directive(remainder)
    has_broad_all = _BROAD_ALL_PHRASE_RE.search(remainder) is not None
    scope_text = _BROAD_ALL_PHRASE_RE.sub(" ", remainder)
    targets = _extract_targets(scope_text, quotes)
    has_all = has_broad_all or _ALL_SCOPE_RE.search(scope_text) is not None
    if targets is not None:
        if has_all:
            raise ClarificationRequiredError(
                "conflicting_scope",
                "query specifies both full-answer and selected scopes",
            )
        return VerificationRequest(
            request_kind="initial",
            mode="selected",
            targets=targets,
            supplement=supplement,
        )
    if _EMPTY_SELECTED_RE.search(scope_text) or (
        not has_all and _DANGLING_TARGET_RE.search(scope_text) is not None
    ):
        raise ClarificationRequiredError(
            "empty_scope",
            "selected verification scope must specify concrete targets",
        )
    if _AMBIGUOUS_REF_RE.search(scope_text):
        raise ClarificationRequiredError(
            "ambiguous_scope",
            "verification target reference is ambiguous",
        )
    return VerificationRequest(
        request_kind="initial",
        mode="all",
        supplement=supplement,
    )


def extract_verification_intent(query_text: str) -> VerificationRequest | None:
    """Extract an explicit verification request from natural-language text.

    Leaves ``supplement=None`` when supplement retrieval is not mentioned so
    a dedicated UI/API supplement toggle does not trigger a false conflict.
    """
    if not isinstance(query_text, str) or not query_text.strip():
        return None
    quotes, has_empty_quote, unquoted = _extract_and_mask_quotes(query_text)
    has_neg_verify = _NEGATED_VERIFY_RE.search(unquoted) is not None
    without_neg = _NEGATED_VERIFY_RE.sub(" ", unquoted)
    recheck_req, remainder = _extract_recheck_request(without_neg)
    has_verify = _VERIFY_CUE_RE.search(remainder) is not None
    if has_neg_verify and (has_verify or recheck_req is not None):
        raise ClarificationRequiredError(
            "conflicting_scope",
            "query mixes verification and skip-verification instructions",
        )
    if recheck_req is not None:
        _validate_recheck_remainder(
            remainder, quotes, has_empty_quote, has_verify
        )
        return recheck_req
    if not has_verify:
        return None
    return _resolve_initial_intent(remainder, quotes, has_empty_quote)


def _validate_request_type(
    request: VerificationRequest | None, label: str
) -> None:
    if request is not None and not isinstance(request, VerificationRequest):
        raise ClarificationRequiredError(
            "invalid_option",
            f"{label} must be a VerificationRequest or None",
        )


def _normalize_id_sequence(raw: object, field_name: str) -> tuple[str, ...]:
    if not isinstance(raw, (tuple, list)):
        raise ClarificationRequiredError(
            "invalid_option",
            f"{field_name} must be a sequence of identifier strings",
        )
    items: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not _ID_RE.fullmatch(item):
            raise ClarificationRequiredError(
                "invalid_option",
                f"{field_name} contains an invalid identifier",
            )
        items.append(item)
    return tuple(sorted(set(items)))


def _normalize_quote_sequence(raw: object) -> tuple[str, ...]:
    if not isinstance(raw, (tuple, list)):
        raise ClarificationRequiredError(
            "invalid_option",
            "quotes must be a sequence of non-blank strings",
        )
    items: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item.strip() or "\x00" in item:
            raise ClarificationRequiredError(
                "invalid_option",
                "quotes contains a blank or invalid string",
            )
        items.append(item)
    return tuple(sorted(set(items)))


def _normalize_targets(
    targets: VerificationTargets | None,
) -> VerificationTargets:
    if not isinstance(targets, VerificationTargets):
        raise ClarificationRequiredError(
            "empty_scope",
            "selected verification mode requires VerificationTargets",
        )
    sections = _normalize_id_sequence(targets.section_ids, "section_ids")
    quotes = _normalize_quote_sequence(targets.quotes)
    claims = _normalize_id_sequence(targets.claim_ids, "claim_ids")
    if not (sections or quotes or claims):
        raise ClarificationRequiredError(
            "empty_scope",
            "selected verification targets must not be empty",
        )
    try:
        return VerificationTargets(
            section_ids=sections, quotes=quotes, claim_ids=claims
        )
    except ValidationError:
        raise ClarificationRequiredError(
            "invalid_option",
            "selected verification targets failed validation",
        ) from None


def _validate_single_request(req: VerificationRequest) -> _ParsedRequest:
    if req.request_kind == "recheck":
        if (
            not isinstance(req.recheck_of, str)
            or not _ID_RE.fullmatch(req.recheck_of)
            or req.mode is not None
            or req.targets is not None
            or req.supplement is not None
        ):
            raise ClarificationRequiredError(
                "invalid_option",
                "recheck request must specify only a valid recheck_of id",
            )
        return ("recheck", None, None, None, req.recheck_of)
    if req.request_kind != "initial":
        raise ClarificationRequiredError(
            "invalid_option",
            "request_kind must be initial or recheck",
        )
    if req.mode not in ("auto", "all", "selected"):
        raise ClarificationRequiredError(
            "invalid_option",
            "initial request requires mode auto, all, or selected",
        )
    if req.recheck_of is not None:
        raise ClarificationRequiredError(
            "invalid_option",
            "initial request must not set recheck_of",
        )
    if req.mode == "selected":
        return (
            "initial",
            "selected",
            _normalize_targets(req.targets),
            req.supplement,
            None,
        )
    if req.targets is not None:
        raise ClarificationRequiredError(
            "invalid_option",
            "targets are allowed only when mode is selected",
        )
    return ("initial", req.mode, None, req.supplement, None)


def _merge_initial_requests(
    parsed_intent: _ParsedRequest,
    parsed_option: _ParsedRequest,
) -> tuple[VerificationMode | None, VerificationTargets | None, bool]:
    _, i_mode, i_targets, i_supp, _ = parsed_intent
    _, o_mode, o_targets, o_supp, _ = parsed_option
    if i_supp is not None and o_supp is not None and i_supp != o_supp:
        raise ClarificationRequiredError(
            "conflicting_supplement",
            "intent and option conflict on supplemental retrieval",
        )
    supplement_requested = bool(o_supp if o_supp is not None else i_supp)
    if i_mode == "auto":
        return (o_mode, o_targets, supplement_requested)
    if o_mode == "auto":
        return (i_mode, i_targets, supplement_requested)
    if i_mode != o_mode:
        raise ClarificationRequiredError(
            "conflicting_scope",
            "intent and option specify conflicting verification scopes",
        )
    if i_mode == "selected" and i_targets != o_targets:
        raise ClarificationRequiredError(
            "conflicting_scope",
            "intent and option specify different selected targets",
        )
    return (o_mode, o_targets, supplement_requested)


def _merge_requests(
    intent: VerificationRequest | None,
    option: VerificationRequest | None,
) -> tuple[
    VerificationMode | None, VerificationTargets | None, bool, str | None
]:
    _validate_request_type(intent, "intent")
    _validate_request_type(option, "option")
    if intent is None and option is None:
        return ("auto", None, False, None)
    if intent is None or option is None:
        active = option if option is not None else intent
        assert active is not None
        _, mode, targets, supplement, recheck_of = _validate_single_request(
            active
        )
        return (mode, targets, bool(supplement), recheck_of)

    parsed_intent = _validate_single_request(intent)
    parsed_option = _validate_single_request(option)
    if parsed_intent[0] != parsed_option[0]:
        raise ClarificationRequiredError(
            "conflicting_recheck",
            "intent and option conflict between initial and recheck",
        )
    if parsed_intent[0] == "recheck":
        if parsed_intent[4] != parsed_option[4]:
            raise ClarificationRequiredError(
                "conflicting_recheck",
                "intent and option specify different recheck_of targets",
            )
        return (None, None, False, parsed_option[4])
    mode, targets, supplement_requested = _merge_initial_requests(
        parsed_intent, parsed_option
    )
    return (mode, targets, supplement_requested, None)


def _serialize_targets(
    targets: VerificationTargets | None,
) -> dict[str, list[str]] | None:
    if targets is None:
        return None
    return {
        "claim_ids": sorted(set(targets.claim_ids)),
        "quotes": sorted(set(targets.quotes)),
        "section_ids": sorted(set(targets.section_ids)),
    }


def compute_request_signature(
    agent: str,
    rule_version: str,
    scope: VerificationScope,
    verification_required: bool,
) -> str:
    """Compute a canonical SHA-256 signature for cache-safe plan identity."""
    payload: dict[str, object] = {
        "agent": normalize_agent(agent),
        "mode": scope.mode,
        "recheck_of": scope.recheck_of,
        "rule_version": rule_version,
        "supplement_authorized": bool(
            scope.supplement_requested and scope.supplement_authorized
        ),
        "supplement_requested": bool(scope.supplement_requested),
        "targets": _serialize_targets(scope.targets),
        "verification_required": bool(verification_required),
    }
    return canonical_sha256(payload)


def _resolve_server_supplement_auth(
    access: AccessContext | None,
    supplement_authorized: bool,
) -> bool:
    if not isinstance(supplement_authorized, bool):
        raise TypeError("supplement_authorized must be a bool")
    if access is None:
        return supplement_authorized
    if not isinstance(access, AccessContext):
        raise TypeError("access must be an AccessContext or None")
    if supplement_authorized and not access.supplement_authorized:
        raise ValueError("supplement_authorized conflicts with access context")
    return access.supplement_authorized


def _resolve_required_commitment(
    scope: VerificationScope,
    required_commitment: bool | None,
) -> bool:
    if required_commitment is not None and not isinstance(
        required_commitment, bool
    ):
        raise TypeError("required_commitment must be a bool or None")
    explicit = (
        scope.recheck_of is not None
        or scope.mode in ("all", "selected")
        or scope.supplement_requested
    )
    if explicit and required_commitment is False:
        raise ValueError(
            "cannot waive required commitment for explicit verification"
        )
    return bool(explicit or required_commitment)


def _validate_rule_version(rule_version: str) -> str:
    if not isinstance(rule_version, str) or not rule_version.strip():
        raise ValueError("rule_version must be a non-blank string")
    if rule_version.strip() != rule_version:
        raise ValueError("rule_version must not have outer whitespace")
    return rule_version


def _build_scope(
    intent: VerificationRequest | None,
    option: VerificationRequest | None,
    server_auth: bool,
) -> VerificationScope:
    mode, targets, supplement_requested, recheck_of = _merge_requests(
        intent, option
    )
    return VerificationScope(
        mode=mode,
        targets=targets,
        supplement_requested=supplement_requested,
        supplement_authorized=bool(supplement_requested and server_auth),
        recheck_of=recheck_of,
    )


def resolve_request(
    agent: str,
    intent: VerificationRequest | None,
    option: VerificationRequest | None,
    *,
    options: AdmissionOptions | None = None,
) -> VerificationPlan:
    """Resolve agent, NL intent, and explicit option into one locked plan.

    Args:
        agent: Resolved agent name or alias for a supported primary agent.
        intent: Optional request extracted from natural-language text.
        option: Optional explicit structured request from UI, HTTP, or MCP.
        options: Optional server-side rule version, authorization, commitment
            lock, and routing lock settings.

    Returns:
        Immutable ``VerificationPlan`` with canonical ``request_signature``.

    Raises:
        ClarificationRequiredError: On conflicting, empty, or ambiguous input.
        ValueError: On unsupported agents, invalid rule version, or attempts
            to elevate authorization or waive explicit commitments.
    """
    cfg = options if options is not None else AdmissionOptions()
    canonical_agent = normalize_agent(agent)
    rule_version = _validate_rule_version(cfg.rule_version)
    server_auth = _resolve_server_supplement_auth(
        cfg.access, cfg.supplement_authorized
    )
    scope = _build_scope(intent, option, server_auth)
    verification_required = _resolve_required_commitment(
        scope, cfg.required_commitment
    )
    signature = compute_request_signature(
        canonical_agent, rule_version, scope, verification_required
    )
    lock = PlanLock(
        rule_version=rule_version,
        verification_required=verification_required,
        request_signature=signature,
        locked_at_admission=True,
        locked_at_routing=bool(cfg.locked_at_routing),
    )
    return VerificationPlan(agent=canonical_agent, scope=scope, lock=lock)


def lock_plan_at_routing(
    plan: VerificationPlan, resolved_agent: str
) -> VerificationPlan:
    """Confirm the routed agent matches ``plan`` and lock routing state."""
    canonical_agent = normalize_agent(resolved_agent)
    if canonical_agent != plan.agent:
        raise ValueError(
            "routed agent mismatch: cannot mutate admitted verification plan"
        )
    if plan.locked_at_routing:
        return plan
    return replace(plan, lock=replace(plan.lock, locked_at_routing=True))
