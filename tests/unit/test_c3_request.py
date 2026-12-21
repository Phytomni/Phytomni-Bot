# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Unit tests for C3 verification intent resolution and plan locking."""

from __future__ import annotations

import hashlib
from dataclasses import FrozenInstanceError
from typing import Any, Literal, cast

import pytest

from mcp_server_phytomni.agents.shared.claim_verification import (
    DEFAULT_VERIFICATION_RULE_VERSION,
    AccessContext,
    AdmissionOptions,
    CheckResult,
    ClarificationRequired,
    ClarificationRequiredError,
    Corpus,
    Delivery,
    FrozenAnswer,
    Inventory,
    PlanLock,
    Summary,
    SummaryCounts,
    VerificationOutputs,
    VerificationPlan,
    VerificationRecordMeta,
    VerificationRun,
    VerificationScope,
    compute_request_signature,
    extract_verification_intent,
    lock_plan_at_routing,
    normalize_agent,
    resolve_request,
    sanitize_brief_gene_identifier,
)
from mcp_server_phytomni.contracts.claim_evidence import (
    AnswerIdentityNonV2,
    VerificationRequest,
    VerificationTargets,
)


def _initial(
    mode: Literal["auto", "all", "selected"],
    *,
    targets: VerificationTargets | None = None,
    supplement: bool | None = None,
) -> VerificationRequest:
    return VerificationRequest(
        request_kind="initial",
        mode=mode,
        targets=targets,
        supplement=supplement,
    )


def _recheck(recheck_of: str) -> VerificationRequest:
    return VerificationRequest(request_kind="recheck", recheck_of=recheck_of)


def test_resolve_request_unscoped_and_auto_defaults() -> None:
    """Verify unscoped prompts default to all without supplement."""
    assert ClarificationRequired is ClarificationRequiredError

    intent = extract_verification_intent("请核验")
    assert intent is not None
    assert intent.request_kind == "initial"
    assert intent.mode == "all"
    assert intent.supplement is None

    plan = resolve_request("review", intent, None)
    assert plan.agent == "review"
    assert plan.mode == "all"
    assert plan.targets is None
    assert plan.supplement_requested is False
    assert plan.supplement_authorized is False
    assert plan.recheck_of is None
    assert plan.rule_version == DEFAULT_VERIFICATION_RULE_VERSION
    assert plan.verification_required is True
    assert plan.locked_at_admission is True
    assert plan.locked_at_routing is True
    assert plan.request_kind == "initial"
    assert len(plan.request_signature) == 64

    en_plan = resolve_request(
        "knowledge", extract_verification_intent("please verify"), None
    )
    assert en_plan.mode == "all"
    assert en_plan.supplement_requested is False
    assert en_plan.verification_required is True

    for query in ("", "   ", "解释一下光合作用", "不要核验", "skip verify"):
        assert extract_verification_intent(query) is None

    auto_plan = resolve_request("knowledge", None, None)
    assert auto_plan.mode == "auto"
    assert auto_plan.supplement_requested is False
    assert auto_plan.verification_required is False


def test_resolve_request_supplement_tri_state_and_auth() -> None:
    """Verify supplement directives stay separate from server authority."""
    unscoped_intent = extract_verification_intent("请核验")
    combined = resolve_request(
        "review",
        unscoped_intent,
        _initial("all", supplement=True),
    )
    assert combined.supplement_requested is True
    assert combined.supplement_authorized is False

    access_allowed = AccessContext(
        owner_id="owner-1",
        tenant_id="tenant-1",
        material_permissions=frozenset({"mat-1"}),
        supplement_authorized=True,
    )
    authorized_plan = resolve_request(
        "review",
        unscoped_intent,
        _initial("all", supplement=True),
        options=AdmissionOptions(access=access_allowed),
    )
    assert authorized_plan.supplement_requested is True
    assert authorized_plan.supplement_authorized is True

    dormant_auth_plan = resolve_request(
        "review",
        unscoped_intent,
        None,
        options=AdmissionOptions(access=access_allowed),
    )
    assert dormant_auth_plan.supplement_requested is False
    assert dormant_auth_plan.supplement_authorized is False

    with pytest.raises(ClarificationRequired) as exc_pos_neg:
        resolve_request(
            "review",
            extract_verification_intent("请核验并补充检索"),
            _initial("all", supplement=False),
        )
    assert exc_pos_neg.value.reason_code == "conflicting_supplement"

    with pytest.raises(ClarificationRequired) as exc_neg_pos:
        resolve_request(
            "review",
            extract_verification_intent("请核验，不要补充检索"),
            _initial("all", supplement=True),
        )
    assert exc_neg_pos.value.reason_code == "conflicting_supplement"

    with pytest.raises(ClarificationRequired) as exc_internal:
        extract_verification_intent("请核验并补充检索，但不要补充检索")
    assert exc_internal.value.reason_code == "conflicting_supplement"

    access_denied = AccessContext(
        owner_id="owner-1", supplement_authorized=False
    )
    with pytest.raises(ValueError, match="supplement_authorized"):
        resolve_request(
            "review",
            extract_verification_intent("请核验并补充检索"),
            None,
            options=AdmissionOptions(
                access=access_denied, supplement_authorized=True
            ),
        )

    assert (
        resolve_request(
            "knowledge",
            extract_verification_intent("please verify without supplemental"),
            None,
        ).supplement_requested
        is False
    )
    assert (
        resolve_request(
            "knowledge",
            extract_verification_intent(
                "please verify with supplemental retrieval"
            ),
            None,
        ).supplement_requested
        is True
    )
    assert (
        resolve_request(
            "knowledge",
            extract_verification_intent("请核验，仅核验已有证据"),
            None,
        ).supplement_requested
        is False
    )
    kw_auth = resolve_request(
        "knowledge",
        extract_verification_intent("请核验并补检"),
        None,
        options=AdmissionOptions(supplement_authorized=True),
    )
    assert kw_auth.supplement_requested is True
    assert kw_auth.supplement_authorized is True


def test_resolve_request_scope_precedence_and_targets() -> None:
    """Verify explicit scopes beat auto mode and preserve exact quotes."""
    selected_abs = _initial(
        "selected", targets=VerificationTargets(section_ids=("abstract",))
    )
    assert resolve_request("review", None, selected_abs).mode == "selected"
    assert (
        resolve_request("review", _initial("auto"), selected_abs).mode
        == "selected"
    )
    assert (
        resolve_request(
            "review",
            extract_verification_intent("只核验摘要"),
            _initial("auto"),
        ).mode
        == "selected"
    )
    assert resolve_request(
        "review",
        extract_verification_intent("只核验摘要"),
        selected_abs,
    ).targets == VerificationTargets(section_ids=("abstract",))
    assert (
        resolve_request(
            "review",
            extract_verification_intent("请核验"),
            _initial("all"),
        ).mode
        == "all"
    )

    claim_intent = extract_verification_intent("核验事实 c1, c2")
    assert claim_intent is not None
    assert claim_intent.targets == VerificationTargets(claim_ids=("c1", "c2"))

    quote_intent = extract_verification_intent(
        "核验“OsSYN1  increases  yield”"
    )
    assert quote_intent is not None
    assert quote_intent.targets == VerificationTargets(
        quotes=("OsSYN1  increases  yield",)
    )

    sec_intent = extract_verification_intent("verify section sec-2")
    assert sec_intent is not None
    assert sec_intent.targets == VerificationTargets(section_ids=("sec-2",))


def test_resolve_request_scope_conflicts_and_bypasses() -> None:
    """Verify conflicting, empty, ambiguous, and malformed scopes raise."""
    selected_abs = _initial(
        "selected", targets=VerificationTargets(section_ids=("abstract",))
    )
    selected_res = _initial(
        "selected", targets=VerificationTargets(section_ids=("results",))
    )

    with pytest.raises(ClarificationRequired) as exc_all_sel:
        resolve_request(
            "review",
            extract_verification_intent("请核验"),
            selected_abs,
        )
    assert exc_all_sel.value.reason_code == "conflicting_scope"

    with pytest.raises(ClarificationRequired) as exc_diff_sel:
        resolve_request(
            "review",
            extract_verification_intent("只核验摘要"),
            selected_res,
        )
    assert exc_diff_sel.value.reason_code == "conflicting_scope"

    with pytest.raises(ClarificationRequired) as exc_nl_conflict:
        extract_verification_intent("核验全部，但只核验摘要")
    assert exc_nl_conflict.value.reason_code == "conflicting_scope"

    for empty_query in ("只核验这一部分", "verify selected", "核验选定内容"):
        with pytest.raises(ClarificationRequired) as exc_empty:
            extract_verification_intent(empty_query)
        assert exc_empty.value.reason_code == "empty_scope"

    with pytest.raises(ClarificationRequired) as exc_amb:
        extract_verification_intent("只核验上述内容")
    assert exc_amb.value.reason_code == "ambiguous_scope"

    bad_requests = [
        (
            "empty_scope",
            VerificationRequest.model_construct(
                request_kind="initial",
                mode="selected",
                targets=VerificationTargets.model_construct(
                    section_ids=(), quotes=(), claim_ids=()
                ),
                supplement=None,
                recheck_of=None,
            ),
        ),
        (
            "empty_scope",
            VerificationRequest.model_construct(
                request_kind="initial",
                mode="selected",
                targets=None,
                supplement=None,
                recheck_of=None,
            ),
        ),
        (
            "invalid_option",
            VerificationRequest.model_construct(
                request_kind="initial",
                mode="bogus",
                targets=None,
                supplement=None,
                recheck_of=None,
            ),
        ),
        (
            "invalid_option",
            VerificationRequest.model_construct(
                request_kind="bogus",
                mode="all",
                targets=None,
                supplement=None,
                recheck_of=None,
            ),
        ),
        (
            "invalid_option",
            VerificationRequest.model_construct(
                request_kind="initial",
                mode="all",
                targets=None,
                supplement=None,
                recheck_of="ver-1",
            ),
        ),
        (
            "invalid_option",
            VerificationRequest.model_construct(
                request_kind="initial",
                mode="all",
                targets=VerificationTargets(section_ids=("abstract",)),
                supplement=None,
                recheck_of=None,
            ),
        ),
        (
            "invalid_option",
            VerificationRequest.model_construct(
                request_kind="recheck",
                mode="all",
                targets=None,
                supplement=None,
                recheck_of="ver-1",
            ),
        ),
        (
            "invalid_option",
            cast(VerificationRequest, "not-a-request"),
        ),
    ]
    for expected_code, bad_req in bad_requests:
        with pytest.raises(ClarificationRequired) as exc_bad:
            resolve_request("review", None, bad_req)
        assert exc_bad.value.reason_code == expected_code


def test_resolve_request_recheck_and_conflicts() -> None:
    """Verify recheck requests bind to one parent ID and reject conflicts."""
    plan_cn = resolve_request(
        "review", extract_verification_intent("复核 ver-001"), None
    )
    plan_en = resolve_request(
        "review",
        extract_verification_intent("recheck ver-001"),
        _recheck("ver-001"),
    )
    assert plan_cn == plan_en
    assert plan_cn.request_kind == "recheck"
    assert plan_cn.recheck_of == "ver-001"
    assert plan_cn.mode is None
    assert plan_cn.targets is None
    assert plan_cn.supplement_requested is False
    assert plan_cn.verification_required is True

    recheck_again = resolve_request(
        "review", extract_verification_intent("请重新核验 ver-001"), None
    )
    assert recheck_again == plan_cn

    with pytest.raises(ClarificationRequired) as exc_missing_id:
        extract_verification_intent("复核")
    assert exc_missing_id.value.reason_code == "ambiguous_scope"

    with pytest.raises(ClarificationRequired) as exc_diff_id:
        resolve_request(
            "review",
            extract_verification_intent("复核 ver-001"),
            _recheck("ver-002"),
        )
    assert exc_diff_id.value.reason_code == "conflicting_recheck"

    with pytest.raises(ClarificationRequired) as exc_init_vs_recheck:
        resolve_request(
            "review",
            extract_verification_intent("复核 ver-001"),
            _initial("all"),
        )
    assert exc_init_vs_recheck.value.reason_code == "conflicting_recheck"

    with pytest.raises(ClarificationRequired) as exc_auto_vs_recheck:
        resolve_request("review", _initial("auto"), _recheck("ver-001"))
    assert exc_auto_vs_recheck.value.reason_code == "conflicting_recheck"

    with pytest.raises(ClarificationRequired) as exc_nl_recheck:
        extract_verification_intent("复核 ver-001 并核验全部")
    assert exc_nl_recheck.value.reason_code == "conflicting_recheck"


def test_brief_gene_identifier_preservation_and_rejection() -> None:
    """Verify BriefGene identifiers stay intact and reject embedded options."""
    opt = _initial("all", supplement=True)
    for gene_id in (
        "Os01g0100100",
        "LOC_Os01g01010.1",
        "osa:4324001",
        "AT1G01010",
        "Os01g0100100-1",
    ):
        assert sanitize_brief_gene_identifier(gene_id, opt) == gene_id
    assert (
        sanitize_brief_gene_identifier("  Os01g0100100  ", opt)
        == "Os01g0100100"
    )
    assert resolve_request("BriefGeneAgent", None, opt).agent == "brief_gene"

    for bad_id in (
        "",
        "   ",
        "Os01g0100100 请核验",
        "Os01g0100100 --verify all",
        "Os01g0100100:verify",
        "Os01g0100100_supplement",
        "Os01g0100100-recheck",
        "Os01g0100100;mode=all",
        "Os01g0100100\n核验",
    ):
        with pytest.raises(ClarificationRequired) as exc:
            sanitize_brief_gene_identifier(bad_id, opt)
        assert exc.value.reason_code == "invalid_brief_gene_identifier"

    non_str_id: Any = 123
    with pytest.raises(ClarificationRequired) as exc_non_str:
        sanitize_brief_gene_identifier(non_str_id, opt)
    assert exc_non_str.value.reason_code == "invalid_brief_gene_identifier"


def test_channel_equivalence_and_signature_isolation() -> None:
    """Verify equivalent Web/HTTP/MCP inputs match and distinct ones differ."""
    web_plan = resolve_request(
        "ReviewAgent",
        None,
        _initial(
            "selected",
            targets=VerificationTargets(section_ids=("results", "abstract")),
        ),
    )
    http_plan = resolve_request(
        "review",
        None,
        _initial(
            "selected",
            targets=VerificationTargets(section_ids=("abstract", "results")),
        ),
    )
    mcp_req = VerificationRequest.model_validate(
        {
            "request_kind": "initial",
            "mode": "selected",
            "targets": {"section_ids": ["abstract", "results"]},
        }
    )
    mcp_plan = resolve_request("review_agent", None, mcp_req)
    assert web_plan == http_plan == mcp_plan
    assert (
        web_plan.request_signature
        == http_plan.request_signature
        == mcp_plan.request_signature
    )

    abs_scope = VerificationScope(
        mode="selected",
        targets=VerificationTargets(section_ids=("abstract",)),
    )
    base = compute_request_signature(
        "review", DEFAULT_VERIFICATION_RULE_VERSION, abs_scope, True
    )
    variants = [
        compute_request_signature(
            "knowledge", DEFAULT_VERIFICATION_RULE_VERSION, abs_scope, True
        ),
        compute_request_signature("review", "c3-v2-rule-2", abs_scope, True),
        compute_request_signature(
            "review",
            DEFAULT_VERIFICATION_RULE_VERSION,
            VerificationScope(mode="all"),
            True,
        ),
        compute_request_signature(
            "review",
            DEFAULT_VERIFICATION_RULE_VERSION,
            VerificationScope(
                mode="selected",
                targets=VerificationTargets(section_ids=("results",)),
            ),
            True,
        ),
        compute_request_signature(
            "review",
            DEFAULT_VERIFICATION_RULE_VERSION,
            VerificationScope(
                mode="selected",
                targets=VerificationTargets(quotes=("abstract",)),
            ),
            True,
        ),
        compute_request_signature(
            "review",
            DEFAULT_VERIFICATION_RULE_VERSION,
            VerificationScope(
                mode="selected",
                targets=VerificationTargets(section_ids=("abstract",)),
                supplement_requested=True,
                supplement_authorized=False,
            ),
            True,
        ),
        compute_request_signature(
            "review",
            DEFAULT_VERIFICATION_RULE_VERSION,
            VerificationScope(
                mode="selected",
                targets=VerificationTargets(section_ids=("abstract",)),
                supplement_requested=True,
                supplement_authorized=True,
            ),
            True,
        ),
        compute_request_signature(
            "review",
            DEFAULT_VERIFICATION_RULE_VERSION,
            VerificationScope(mode=None, recheck_of="ver-001"),
            True,
        ),
        compute_request_signature(
            "review", DEFAULT_VERIFICATION_RULE_VERSION, abs_scope, False
        ),
        compute_request_signature(
            "review",
            DEFAULT_VERIFICATION_RULE_VERSION,
            VerificationScope(
                mode="selected",
                targets=VerificationTargets(quotes=("a b",)),
            ),
            True,
        ),
        compute_request_signature(
            "review",
            DEFAULT_VERIFICATION_RULE_VERSION,
            VerificationScope(
                mode="selected",
                targets=VerificationTargets(quotes=("a  b",)),
            ),
            True,
        ),
    ]
    assert len(set([base, *variants])) == len(variants) + 1


def test_agent_validation_commitment_and_locking() -> None:
    """Verify unsupported agents, commitments, options, and routing locks."""
    assert normalize_agent("ReviewAgent") == "review"
    assert normalize_agent("KnowledgeAgent") == "knowledge"
    assert normalize_agent("BriefGeneAgent") == "brief_gene"

    for bad_agent in ("research", "deep_genome", "chat", ""):
        with pytest.raises(ValueError, match="unsupported verification agent"):
            resolve_request(bad_agent, None, None)

    with pytest.raises(ValueError, match="must be a string"):
        normalize_agent(cast(str, 42))

    with pytest.raises(ValueError, match="<invalid>"):
        normalize_agent("bad token secret=xyz!")

    auto_required = resolve_request(
        "knowledge",
        None,
        None,
        options=AdmissionOptions(required_commitment=True),
    )
    assert auto_required.mode == "auto"
    assert auto_required.verification_required is True

    with pytest.raises(ValueError, match="commitment"):
        resolve_request(
            "review",
            extract_verification_intent("请核验"),
            None,
            options=AdmissionOptions(required_commitment=False),
        )

    for bad_rule in ("   ", " c3-v2-rule-1 "):
        with pytest.raises(ValueError, match="rule_version"):
            resolve_request(
                "review",
                None,
                None,
                options=AdmissionOptions(rule_version=bad_rule),
            )

    with pytest.raises(TypeError, match="supplement_authorized"):
        resolve_request(
            "review",
            None,
            None,
            options=AdmissionOptions(supplement_authorized=cast(bool, "true")),
        )

    with pytest.raises(TypeError, match="access"):
        resolve_request(
            "review",
            None,
            None,
            options=AdmissionOptions(access=cast(AccessContext, "bad")),
        )

    with pytest.raises(TypeError, match="required_commitment"):
        resolve_request(
            "review",
            None,
            None,
            options=AdmissionOptions(required_commitment=cast(bool, 1)),
        )

    admitted = resolve_request(
        "review",
        extract_verification_intent("请核验"),
        None,
        options=AdmissionOptions(locked_at_routing=False),
    )
    assert admitted.locked_at_admission is True
    assert admitted.locked_at_routing is False

    routed = lock_plan_at_routing(admitted, "ReviewAgent")
    assert routed.locked_at_routing is True
    assert routed.request_signature == admitted.request_signature
    assert lock_plan_at_routing(routed, "review") is routed

    with pytest.raises(ValueError, match="mismatch"):
        lock_plan_at_routing(admitted, "knowledge")


def test_negated_supplement_phrases_never_invert() -> None:
    """Verify negated CN/EN supplement phrases resolve to False."""
    for query in (
        "请核验，不要补充外部文献",
        "请核验，不要检索新文献",
        "请核验，无需检索新文献",
        "请核验，不要做补充检索",
        "please verify without retrieving additional papers",
        "please verify, do not retrieve additional literature",
        "please verify, don't do supplemental search",
        "please verify without doing supplemental retrieval",
    ):
        plan = resolve_request(
            "review", extract_verification_intent(query), None
        )
        assert plan.mode == "all", query
        assert plan.supplement_requested is False, query

    with pytest.raises(ClarificationRequired) as exc_mix:
        extract_verification_intent("请核验，补充检索但不要补充外部文献")
    assert exc_mix.value.reason_code == "conflicting_supplement"


def test_recheck_rejects_extra_ids_supplement_and_scopes() -> None:
    """Verify recheck never drops extra IDs, supplement, or scope cues."""
    for query in (
        "复核 ver-001 和 ver-002",
        "recheck ver-001 and ver-002",
        "复核 ver-001, ver-002",
        "复核 ver-001，复核 ver-002",
        "复核 ver-001 并补充检索",
        "复核 ver-001，不要补充检索",
        "复核 ver-001，只核验摘要",
        "复核 ver-001 全部",
        "复核 ver-001 这一部分",
        "复核 ver-001 上述内容",
        "复核 ver-001 “OsSYN1 increases yield”",
    ):
        with pytest.raises(ClarificationRequired) as exc:
            extract_verification_intent(query)
        assert exc.value.reason_code == "conflicting_recheck", query


def test_quoted_text_masked_and_broad_all_phrases() -> None:
    """Verify quotes do not leak cues and broad all-phrases stay all."""
    quote_all = extract_verification_intent(
        "核验“all rice plants tolerate salt”"
    )
    assert quote_all is not None
    assert quote_all.mode == "selected"
    assert quote_all.targets == VerificationTargets(
        quotes=("all rice plants tolerate salt",)
    )

    quote_sec = extract_verification_intent(
        "核验“this method improves results”"
    )
    assert quote_sec is not None
    assert quote_sec.mode == "selected"
    assert quote_sec.targets == VerificationTargets(
        quotes=("this method improves results",)
    )

    quote_supp = extract_verification_intent(
        "核验“supplemental retrieval failed”"
    )
    assert quote_supp is not None
    assert quote_supp.mode == "selected"
    assert quote_supp.supplement is None
    assert quote_supp.targets == VerificationTargets(
        quotes=("supplemental retrieval failed",)
    )

    quote_single = extract_verification_intent(
        "verify 'OsSYN1 increases yield'"
    )
    assert quote_single is not None
    assert quote_single.targets == VerificationTargets(
        quotes=("OsSYN1 increases yield",)
    )
    assert (
        resolve_request("review", quote_single, None).targets
        == quote_single.targets
    )

    for all_query in (
        "请核验全部结论",
        "请核验所有结果",
        "verify the full answer summary",
        "请核验所有关键事实",
    ):
        intent = extract_verification_intent(all_query)
        assert intent is not None, all_query
        assert intent.mode == "all", all_query

    with pytest.raises(ClarificationRequired) as exc_conflict:
        extract_verification_intent("请核验全部结论，但只核验摘要")
    assert exc_conflict.value.reason_code == "conflicting_scope"


def test_negated_verify_lists_stopwords_and_empty_targets() -> None:
    """Verify verify conflicts, conjoined lists, stopwords, and empties."""
    for conflict_query in (
        "请核验，不要核验摘要",
        "请核验，不要核验",
        "please verify, do not verify",
        "不要核验，复核 ver-001",
    ):
        with pytest.raises(ClarificationRequired) as exc:
            extract_verification_intent(conflict_query)
        assert exc.value.reason_code == "conflicting_scope", conflict_query

    in_abs = extract_verification_intent("verify claims in abstract")
    assert in_abs is not None
    assert in_abs.targets == VerificationTargets(section_ids=("abstract",))

    claims_only = extract_verification_intent("verify claims only")
    assert claims_only is not None
    assert claims_only.mode == "all"
    assert claims_only.targets is None

    c_en = extract_verification_intent("verify claim c1 and c2")
    assert c_en is not None
    assert c_en.targets == VerificationTargets(claim_ids=("c1", "c2"))

    c_cn = extract_verification_intent("核验事实 c1 和 c2")
    assert c_cn is not None
    assert c_cn.targets == VerificationTargets(claim_ids=("c1", "c2"))

    s_en = extract_verification_intent("verify section sec_1 and sec_2")
    assert s_en is not None
    assert s_en.targets == VerificationTargets(section_ids=("sec_1", "sec_2"))

    s_cn = extract_verification_intent("核验章节 sec_1 和 sec_2")
    assert s_cn is not None
    assert s_cn.targets == VerificationTargets(section_ids=("sec_1", "sec_2"))

    for mixed_query in (
        "verify section sec_1 and claim c1",
        "verify claim c1 and section sec_1",
    ):
        mixed = extract_verification_intent(mixed_query)
        assert mixed is not None, mixed_query
        assert mixed.targets == VerificationTargets(
            section_ids=("sec_1",), claim_ids=("c1",)
        ), mixed_query

    claim_hyphen = extract_verification_intent(
        "verify section sec_1 and claim claim-001"
    )
    assert claim_hyphen is not None
    assert claim_hyphen.targets == VerificationTargets(
        section_ids=("sec_1",), claim_ids=("claim-001",)
    )

    for empty_query in (
        "核验“”",
        'verify "   "',
        "verify ''",
        "verify section ",
        "verify section:",
        "核验章节",
        "verify claim ",
    ):
        with pytest.raises(ClarificationRequired) as exc_empty:
            extract_verification_intent(empty_query)
        assert exc_empty.value.reason_code == "empty_scope", empty_query


def test_normalize_targets_wraps_model_construct_bypasses() -> None:
    """Verify malformed bypassed targets raise ClarificationRequiredError."""
    bad_targets_list = [
        VerificationTargets.model_construct(
            section_ids=("bad id!",), quotes=(), claim_ids=()
        ),
        VerificationTargets.model_construct(
            section_ids=(), quotes=("   ",), claim_ids=()
        ),
        VerificationTargets.model_construct(
            section_ids=(), quotes=(), claim_ids=("bad id!",)
        ),
        VerificationTargets.model_construct(
            section_ids=cast(tuple[str, ...], "sec-1"),
            quotes=(),
            claim_ids=(),
        ),
        VerificationTargets.model_construct(
            section_ids=(),
            quotes=cast(tuple[str, ...], "hello"),
            claim_ids=(),
        ),
        VerificationTargets.model_construct(
            section_ids=(),
            quotes=cast(tuple[str, ...], [{"a": 1}]),
            claim_ids=(),
        ),
        VerificationTargets.model_construct(
            section_ids=(),
            quotes=(),
            claim_ids=cast(tuple[str, ...], None),
        ),
    ]
    for bad_targets in bad_targets_list:
        bypassed = VerificationRequest.model_construct(
            request_kind="initial",
            mode="selected",
            targets=bad_targets,
            supplement=None,
            recheck_of=None,
        )
        with pytest.raises(ClarificationRequired) as exc_bad:
            resolve_request("review", None, bypassed)
        assert exc_bad.value.reason_code == "invalid_option"


def test_internal_types_invariants_and_immutability() -> None:
    """Verify frozen internal types enforce scope and digest invariants."""
    access = AccessContext(owner_id="owner-1")
    with pytest.raises(FrozenInstanceError):
        setattr(access, "supplement_authorized", True)

    with pytest.raises(ValueError, match="owner_id"):
        AccessContext(owner_id="   ")

    with pytest.raises(TypeError, match="supplement_authorized"):
        AccessContext(
            owner_id="owner-1",
            supplement_authorized=cast(bool, 1),
        )

    text = "OsSYN1 increases internode length [1]."
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    identity = AnswerIdentityNonV2(
        kind="non_v2", answer_id="ans-1", answer_sha256=digest
    )
    frozen = FrozenAnswer(
        answer_identity=identity,
        text=text,
        answer_sha256=digest,
        agent="review",
    )
    assert frozen.text == text

    with pytest.raises(ValueError, match="answer_sha256"):
        FrozenAnswer(
            answer_identity=identity,
            text=f"{text} ",
            answer_sha256=digest,
            agent="review",
        )

    with pytest.raises(ValueError, match="recheck"):
        VerificationScope(mode="all", recheck_of="ver-1")

    with pytest.raises(ValueError, match="mode"):
        VerificationScope(mode=None)

    with pytest.raises(ValueError, match="targets"):
        VerificationScope(mode="selected")

    with pytest.raises(ValueError, match="supplement_authorized"):
        VerificationScope(mode="all", supplement_authorized=True)

    plan = VerificationPlan(
        agent="review",
        scope=VerificationScope(mode="auto"),
        lock=PlanLock(
            rule_version=DEFAULT_VERIFICATION_RULE_VERSION,
            verification_required=False,
            request_signature="a" * 64,
            locked_at_admission=True,
        ),
    )
    run = VerificationRun(
        plan=plan,
        answer=frozen,
        outputs=VerificationOutputs(
            inventory=Inventory(inventory_status="not_collected"),
            corpus=Corpus(access_scope=access),
            checks=CheckResult(),
            summary=Summary(
                inventory_status="not_collected",
                verification_status="not_requested",
                counts=SummaryCounts(),
            ),
            delivery=Delivery(
                delivery_state="unavailable",
                can_deliver_answer=True,
                degraded=False,
                unavailable_reason="not_requested",
            ),
        ),
        meta=VerificationRecordMeta(),
    )
    assert run.inventory is not None
    assert run.corpus is not None
    assert run.checks is not None
    assert run.summary is not None
    assert run.delivery is not None
    assert run.bundle is None
    assert run.verification_id is None
    assert run.record_kind == "initial"
    assert run.parent_verification_id is None
