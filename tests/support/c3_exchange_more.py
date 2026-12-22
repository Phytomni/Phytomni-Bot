# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Additional real-pipeline C3 v2 exchange scenario builders (S4-S20)."""

from __future__ import annotations

from typing import Any

from mcp_server_phytomni.agents.review.claim_review_rebind import (
    can_rebind,
    rebind_verification_run,
)
from mcp_server_phytomni.agents.shared.claim_verification import (
    AccessContext,
    VerifierRelation,
)
from mcp_server_phytomni.contracts.claim_evidence import (
    AnswerIdentityV2,
    LegacyUncollectedEnvelope,
    validate_against_answer,
)
from tests.support.c3_exchange_scenarios import (
    CheckInput,
    ClaimSpec,
    RuleVerifier,
    SlotMeta,
    SlotSpec,
    make_ctx_entry,
    make_primary_slot,
    make_v2_answer,
    raw_doc,
    run_checked,
    sha256_text,
)


async def build_s4_s5_s6(
    access: AccessContext,
) -> tuple[list[SlotSpec], list[dict[str, Any]]]:
    """Build S4 empty, S5 conflict+unsupported, and S6 legacy slots."""
    s4_text = "No factual claims were requested in this note."
    s4_run, _ = await run_checked(
        make_v2_answer(("exec-a03-s4", "msg-a03-s4", 1), s4_text, "knowledge"),
        CheckInput((), {}, (), RuleVerifier(), "ver-a03-s4"),
        access,
    )
    s5_text = "OsCON1 boosts panicle size [1] [2]. OsCON1 alters leaf angle."
    s5_sup = "OsCON1 significantly increased panicle size in paddy trials."
    s5_con = "OsCON1 significantly decreased panicle size under same plots."
    s5_segs = {"hdl-s5-sup": [("p1", s5_sup)], "hdl-s5-con": [("p1", s5_con)]}
    c1, c2 = "OsCON1 boosts panicle size", "OsCON1 alters leaf angle"
    s5_run, _ = await run_checked(
        make_v2_answer(
            ("exec-a03-s5", "msg-a03-s5", 1),
            s5_text,
            "knowledge",
            (("[1]", "doc-s5-sup"), ("[2]", "doc-s5-con")),
        ),
        CheckInput(
            docs=[
                raw_doc("doc-s5-sup", "hdl-s5-sup", s5_segs["hdl-s5-sup"]),
                raw_doc("doc-s5-con", "hdl-s5-con", s5_segs["hdl-s5-con"]),
            ],
            segs=s5_segs,
            specs=(
                ClaimSpec(c1, c1, citation_refs=("[1]", "[2]")),
                ClaimSpec(c2, c2),
            ),
            verifier=RuleVerifier(
                by_claim_doc={
                    (c1, "doc-s5-sup"): "supports",
                    (c1, "doc-s5-con"): "contradicts",
                }
            ),
            verification_id="ver-a03-s5",
        ),
        access,
    )
    s6_text = "Legacy pre-C3 report answer."
    legacy_env = LegacyUncollectedEnvelope(
        status="unverified",
        reason="legacy_not_collected",
        answer_identity=AnswerIdentityV2(
            kind="v2",
            execution_id="exec-a04-s6",
            message_id="msg-a04-s6",
            output_revision=1,
            answer_sha256=sha256_text(s6_text),
        ),
        source_schema_version=1,
    )
    contexts = [
        make_ctx_entry("doc-s5-sup", s5_sup),
        make_ctx_entry("doc-s5-con", s5_con),
    ]
    slots = [
        make_primary_slot(
            ("slot_a03_s4_empty", "Q-A03-S4", "knowledge"), s4_text, s4_run
        ),
        make_primary_slot(
            ("slot_a03_s5_conflict", "Q-A03-S5", "knowledge"), s5_text, s5_run
        ),
        SlotSpec(
            meta=SlotMeta(
                slot_id="slot_a04_s6_legacy",
                question_id="Q-A04-S6",
                classification=(
                    "legacy_v1",
                    "rep-1",
                    "legacy_uncollected",
                    "unverified",
                ),
            ),
            answer_text=s6_text,
            legacy_envelope=legacy_env,
        ),
    ]
    return slots, contexts


async def _build_a07_review(
    access: AccessContext,
) -> tuple[list[SlotSpec], list[dict[str, Any]]]:
    t_rev1 = (
        "Gene A increases yield [document 001]. "
        "Gene B reduces lodging [document 002]."
    )
    t_rev2 = (
        "Gene A increases yield [document:2]. "
        "Gene B reduces lodging [document:1]."
    )
    rvw_segs = {
        "hdl-rvw-a": [("p1", "Gene A increases yield by 15% in rice.")],
        "hdl-rvw-b": [("p1", "Gene B reduces lodging height by 12%.")],
    }
    ans_rev1 = make_v2_answer(
        ("exec-a07-review", "msg-a07-review", 1),
        t_rev1,
        "review",
        (("[document 001]", "doc-rvw-a"), ("[document 002]", "doc-rvw-b")),
    )
    run_rev1, _ = await run_checked(
        ans_rev1,
        CheckInput(
            docs=[
                raw_doc("doc-rvw-a", "hdl-rvw-a", rvw_segs["hdl-rvw-a"]),
                raw_doc("doc-rvw-b", "hdl-rvw-b", rvw_segs["hdl-rvw-b"]),
            ],
            segs=rvw_segs,
            specs=(
                ClaimSpec(
                    "Gene A increases yield",
                    "Gene A increases yield",
                    citation_refs=("[document 001]",),
                ),
                ClaimSpec(
                    "Gene B reduces lodging",
                    "Gene B reduces lodging",
                    citation_refs=("[document 002]",),
                ),
            ),
            verifier=RuleVerifier(
                by_claim_doc={
                    ("Gene A increases yield", "doc-rvw-a"): "supports",
                    ("Gene B reduces lodging", "doc-rvw-b"): "supports",
                }
            ),
            verification_id="ver-a07-rev1",
        ),
        access,
    )
    ans_rev2 = make_v2_answer(
        ("exec-a07-review", "msg-a07-review", 2),
        t_rev2,
        "review",
        (("[document:2]", "doc-rvw-a"), ("[document:1]", "doc-rvw-b")),
    )
    assert can_rebind(ans_rev1, ans_rev2, previous_corpus=run_rev1.corpus)
    run_rev2 = rebind_verification_run(run_rev1, ans_rev2)
    assert run_rev2 is not None and run_rev2.bundle is not None
    validate_against_answer(run_rev2.bundle, t_rev2)
    rebound_meta = (
        {
            "kind": "v2",
            "execution_id": "exec-a07-review",
            "message_id": "msg-a07-review",
            "output_revision": 1,
            "reason": "citation_renumber",
        },
    )
    contexts = [
        make_ctx_entry("doc-rvw-a", rvw_segs["hdl-rvw-a"][0][1]),
        make_ctx_entry("doc-rvw-b", rvw_segs["hdl-rvw-b"][0][1]),
    ]
    slots = [
        SlotSpec(
            meta=SlotMeta(
                slot_id="slot_a07_review_draft_rev1",
                question_id="Q-A07-REVIEW",
                is_primary_slot=False,
                primary_output_revision=None,
                agent_slug="review",
            ),
            answer_text=t_rev1,
            run=run_rev1,
            bundle=run_rev1.bundle,
        ),
        SlotSpec(
            meta=SlotMeta(
                slot_id="slot_a07_review_final_rev2",
                question_id="Q-A07-REVIEW",
                classification=("c3_v2", "rep-1", "recheck", "collected"),
                primary_output_revision=2,
                agent_slug="review",
            ),
            answer_text=t_rev2,
            run=run_rev2,
            bundle=run_rev2.bundle,
            rebound_from=rebound_meta,
        ),
    ]
    return slots, contexts


async def build_a07_a08(
    access: AccessContext,
) -> tuple[list[SlotSpec], list[dict[str, Any]]]:
    """Build Review draft/rebound pair (A07) and S20 revision pair (A08)."""
    rvw_slots, rvw_ctx = await _build_a07_review(access)
    s20_v1_txt = "OsS20 regulates heading date [1]."
    s20_v2_txt = "OsS20 accelerates heading date under short days [1]."
    s20_segs = {
        "hdl-s20": [("p1", "OsS20 accelerates heading date under short days.")]
    }
    s20_docs = [raw_doc("doc-s20-v2", "hdl-s20", s20_segs["hdl-s20"])]
    s20_r1, _ = await run_checked(
        make_v2_answer(
            ("exec-a08-s20", "msg-a08-s20", 1),
            s20_v1_txt,
            "knowledge",
            (("[1]", "doc-s20-v2"),),
        ),
        CheckInput(
            docs=s20_docs,
            segs=s20_segs,
            specs=(
                ClaimSpec(
                    "OsS20 regulates heading date",
                    "OsS20 regulates heading date",
                    citation_refs=("[1]",),
                ),
            ),
            verifier=RuleVerifier(default_relation="supports"),
            verification_id="ver-a08-rev1",
            primary=False,
        ),
        access,
    )
    s20_r2, _ = await run_checked(
        make_v2_answer(
            ("exec-a08-s20", "msg-a08-s20", 2),
            s20_v2_txt,
            "knowledge",
            (("[1]", "doc-s20-v2"),),
        ),
        CheckInput(
            docs=s20_docs,
            segs=s20_segs,
            specs=(
                ClaimSpec(
                    "OsS20 accelerates heading date under short days",
                    "OsS20 accelerates heading date under short days",
                    qualifiers=("short days",),
                    citation_refs=("[1]",),
                ),
            ),
            verifier=RuleVerifier(default_relation="supports"),
            verification_id="ver-a08-rev2",
            primary=False,
        ),
        access,
    )
    s20_ctx = make_ctx_entry("doc-s20-v2", s20_segs["hdl-s20"][0][1])
    s20_slots = [
        SlotSpec(
            meta=SlotMeta(
                slot_id="slot_a08_s20_rev1",
                question_id="Q-A08-S20",
                is_primary_slot=False,
                primary_output_revision=None,
            ),
            answer_text=s20_v1_txt,
            run=s20_r1,
            bundle=s20_r1.bundle,
        ),
        make_primary_slot(
            ("slot_a08_s20_rev2", "Q-A08-S20", "knowledge"),
            s20_v2_txt,
            s20_r2,
            output_revision=2,
        ),
    ]
    return [*rvw_slots, *s20_slots], [*rvw_ctx, s20_ctx]


async def build_s19_large(
    access: AccessContext,
) -> tuple[SlotSpec, list[dict[str, Any]]]:
    """Build > 16 KiB S19 bundle with tail contradicts and multi-paging."""
    claims = [
        f"OsS19 marker {idx} enhances drought survival" for idx in range(1, 5)
    ]
    text = " ".join(f"{c} [{idx}]." for idx, c in enumerate(claims, start=1))
    segs: dict[str, list[tuple[str, str]]] = {}
    docs: list[dict[str, Any]] = []
    by_doc: dict[str, VerifierRelation] = {}
    contexts: list[dict[str, Any]] = []
    for idx in range(16):
        doc_id, hid = f"doc-s19-{idx:02d}", f"hdl-s19-{idx:02d}"
        body = (
            f"OsS19 marker 1 2 3 4 enhances drought survival in study "
            f"{idx:02d}: " + ("x" * 160)
        )
        segs[hid] = [(f"p{idx + 1}", body)]
        docs.append(raw_doc(doc_id, hid, segs[hid]))
        by_doc[doc_id] = "contradicts" if idx >= 14 else "supports"
        contexts.append(make_ctx_entry(doc_id, body))
    run, _ = await run_checked(
        make_v2_answer(
            ("exec-a09-s19", "msg-a09-s19", 1),
            text,
            "knowledge",
            tuple(
                (f"[{idx}]", f"doc-s19-{idx - 1:02d}") for idx in range(1, 5)
            ),
        ),
        CheckInput(
            docs=docs,
            segs=segs,
            specs=tuple(
                ClaimSpec(c, c, citation_refs=(f"[{idx}]",))
                for idx, c in enumerate(claims, start=1)
            ),
            verifier=RuleVerifier(by_doc=by_doc),
            verification_id="ver-a09-s19",
        ),
        access,
    )
    slot = make_primary_slot(
        ("slot_a09_s19_large", "Q-A09-S19", "knowledge"), text, run
    )
    return slot, contexts
