# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Real-pipeline synthetic scenario builders for C3 v2 exchange tests."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, Literal

from mcp_server_phytomni.agents.shared.claim_verification import (
    AccessContext,
    AdmissionOptions,
    ChannelMaterialHandle,
    CheckExecutionOptions,
    ClaimProposal,
    FrozenAnswer,
    MaterialInaccessibleError,
    MaterialSegment,
    TextSpan,
    VerificationAgent,
    VerificationPlan,
    VerificationRun,
    VerificationTaskInput,
    VerificationVerdict,
    VerifierRelation,
    freeze_corpus,
    resolve_request,
    run_supplement_verification,
    verify_answer,
    verify_primary_answer,
)
from mcp_server_phytomni.agents.shared.claim_verification.types import (
    ExtractionSegment,
)
from mcp_server_phytomni.contracts.claim_evidence import (
    AnswerIdentityV2,
    EvidenceBundle,
    LegacyUncollectedEnvelope,
    VerificationRequest,
    validate_against_answer,
)

OWNER_ID: Final[str] = "alice"
TENANT_ID: Final[str] = "tenant-c3"
A01_DOC_TEXT: Final[str] = (
    "OsSYN1 boosts root growth in vegetative seedlings under moderate drought "
    "in replicated greenhouse plots. "
    + ("Background phenotypic note recorded across control rows. " * 4)
    + "However, OsSYN1 did NOT eliminate lodging; lodging increased by 18% "
    "at maturity in field trials."
)
A05_P9_TEXT: Final[str] = (
    "Contrary to suppression reports, OsSYN1 sustained grain filling under "
    "heat stress across replicated panicle assays."
)


def sha256_text(text: str) -> str:
    """Return lowercase UTF-8 SHA-256 hex digest of ``text``."""
    return hashlib.sha256(text.encode("utf-8", "strict")).hexdigest()


def make_access(
    *,
    owner_id: str = OWNER_ID,
    tenant_id: str | None = TENANT_ID,
    perms: frozenset[str] = frozenset(),
    supplement_authorized: bool = False,
) -> AccessContext:
    """Build a synthetic ``AccessContext`` for exchange verification."""
    return AccessContext(
        owner_id=owner_id,
        tenant_id=tenant_id,
        material_permissions=perms,
        supplement_authorized=supplement_authorized,
    )


def make_v2_answer(
    exec_msg_rev: tuple[str, str, int],
    text: str,
    agent: VerificationAgent,
    raw_citation_map: tuple[tuple[str, str], ...] = (),
) -> FrozenAnswer:
    """Build a ``FrozenAnswer`` bound to an ``AnswerIdentityV2``."""
    execution_id, message_id, output_revision = exec_msg_rev
    digest = sha256_text(text)
    identity = AnswerIdentityV2(
        kind="v2",
        execution_id=execution_id,
        message_id=message_id,
        output_revision=output_revision,
        answer_sha256=digest,
    )
    return FrozenAnswer(identity, text, digest, agent, (), raw_citation_map)


def make_plan(
    agent: VerificationAgent,
    *,
    mode: Literal["auto", "all", "selected"] = "all",
    supplement: bool | None = None,
    access: AccessContext | None = None,
) -> VerificationPlan:
    """Resolve a locked C3 ``VerificationPlan`` for ``agent``."""
    req = VerificationRequest(
        request_kind="initial", mode=mode, supplement=supplement
    )
    opts = AdmissionOptions(
        access=access, supplement_authorized=bool(supplement)
    )
    return resolve_request(agent, None, req, options=opts)


def raw_doc(
    doc_id: str,
    handle_id: str,
    segments: Sequence[tuple[str, str]],
    *,
    version: str = "v1",
    material: tuple[str, str] = ("paper", "retrieval"),
) -> dict[str, Any]:
    """Construct a raw document mapping compatible with ``freeze_corpus``."""
    material_type, source_channel = material
    joined = "".join(text for _loc, text in segments)
    return {
        "doc_id": doc_id,
        "handle_id": handle_id,
        "doc_version": version,
        "material_type": material_type,
        "source_channel": source_channel,
        "acquisition_scope": "full_text",
        "locator_ids": [loc for loc, _text in segments],
        "content_hash": sha256_text(joined),
        "title": f"Study {doc_id}",
        "content": joined,
    }


@dataclass(frozen=True, slots=True)
class ClaimSpec:
    """Atomic claim extraction specification tied to answer substrings."""

    text: str
    quote: str
    qualifiers: tuple[str, ...] = ()
    citation_refs: tuple[str, ...] = ()


def make_scripted_extractor(specs: Sequence[ClaimSpec]) -> Any:
    """Build a deterministic ``SegmentClaimExtractor`` slicing code points."""
    spec_tuple = tuple(specs)
    emitted: set[int] = set()

    async def _extract(
        segment: ExtractionSegment, answer: FrozenAnswer
    ) -> Sequence[ClaimProposal]:
        del answer
        proposals: list[ClaimProposal] = []
        for idx, spec in enumerate(spec_tuple):
            if idx in emitted:
                continue
            pos = segment.text.find(spec.quote)
            if pos < 0:
                continue
            start = segment.start + pos
            proposals.append(
                ClaimProposal(
                    spec.text,
                    spec.quote,
                    TextSpan(
                        start, start + len(spec.quote), segment.section_id
                    ),
                    segment.context,
                    spec.qualifiers,
                    spec.citation_refs,
                )
            )
            emitted.add(idx)
        return proposals

    return _extract


class ExchangeMaterialAccess:
    """In-memory ``MaterialAccess`` supporting D32 denial and updates."""

    def __init__(
        self,
        segments: Mapping[str, Sequence[tuple[str, str]]],
        *,
        denied_handles: set[str] | None = None,
    ) -> None:
        self._segments: dict[str, list[tuple[str, str]]] = {
            k: list(v) for k, v in segments.items()
        }
        self._denied = set(denied_handles or ())

    def add_segments(
        self, segments: Mapping[str, Sequence[tuple[str, str]]]
    ) -> None:
        """Register additional authorized segments for supplement runs."""
        for key, value in segments.items():
            self._segments[key] = list(value)

    def can_access(self, handle: ChannelMaterialHandle) -> bool:
        """Return whether ``handle`` is currently accessible."""
        return handle.handle_id not in self._denied

    def iter_segments(
        self, handle: ChannelMaterialHandle
    ) -> Iterable[MaterialSegment]:
        """Yield synthetic segments or raise D32 inaccessibility error."""
        if handle.handle_id in self._denied:
            raise MaterialInaccessibleError("permission_denied")
        for loc, text in self._segments.get(handle.handle_id, ()):
            yield MaterialSegment(
                handle.doc_id,
                handle.version,
                handle.channel,
                handle.handle_id,
                loc,
                text,
            )


@dataclass
class RuleVerifier:
    """Deterministic ``EvidenceVerifier`` keyed by claim, doc, and locator."""

    by_claim_doc_loc: dict[tuple[str, str, str], VerifierRelation] = field(
        default_factory=dict
    )
    by_claim_doc: dict[tuple[str, str], VerifierRelation] = field(
        default_factory=dict
    )
    by_doc: dict[str, VerifierRelation] = field(default_factory=dict)
    default_relation: VerifierRelation = "none"

    async def __call__(
        self, tasks: Sequence[VerificationTaskInput]
    ) -> Sequence[VerificationVerdict]:
        """Emit deterministic verdicts using explicit configured rules."""
        verdicts: list[VerificationVerdict] = []
        for task in tasks:
            for passage in task.passages:
                rel = self._pick(
                    task.claim_text, passage.doc_id, passage.locator
                )
                snippet = passage.text[:200].strip() if rel != "none" else None
                verdicts.append(
                    VerificationVerdict(
                        task.task_id,
                        passage.doc_id,
                        passage.version,
                        passage.locator,
                        rel,
                        snippet,
                    )
                )
        return verdicts

    def _pick(
        self, claim_text: str, doc_id: str, loc: str
    ) -> VerifierRelation:
        if (claim_text, doc_id, loc) in self.by_claim_doc_loc:
            return self.by_claim_doc_loc[(claim_text, doc_id, loc)]
        if (claim_text, doc_id) in self.by_claim_doc:
            return self.by_claim_doc[(claim_text, doc_id)]
        return self.by_doc.get(doc_id, self.default_relation)


@dataclass(frozen=True, slots=True)
class SlotMeta:
    """Manifest identity and classification fields for one exchange slot."""

    slot_id: str
    question_id: str
    classification: tuple[str, str, str, str] = (
        "c3_v2",
        "rep-1",
        "initial",
        "collected",
    )
    is_primary_slot: bool = True
    primary_output_revision: int | None = 1
    agent_slug: str = "knowledge"

    @property
    def condition(self) -> str:
        """Return experiment condition label."""
        return self.classification[0]

    @property
    def replicate_id(self) -> str:
        """Return replicate identifier."""
        return self.classification[1]

    @property
    def record_kind(self) -> str:
        """Return record kind (initial, supplement, recheck, legacy)."""
        return self.classification[2]

    @property
    def expected_state(self) -> str:
        """Return expected collection state."""
        return self.classification[3]


@dataclass(frozen=True, slots=True)
class SlotSpec:
    """Scenario bundle paired with manifest metadata for one exchange slot."""

    meta: SlotMeta
    answer_text: str
    run: VerificationRun | None = None
    bundle: EvidenceBundle | None = None
    legacy_envelope: LegacyUncollectedEnvelope | None = None
    rebound_from: tuple[dict[str, Any], ...] = ()
    material_access: ExchangeMaterialAccess | None = None

    @property
    def slot_id(self) -> str:
        """Return manifest slot identifier."""
        return self.meta.slot_id


@dataclass(frozen=True, slots=True)
class CheckInput:
    """Bundled corpus, claims, verifier, and flags for ``run_checked``."""

    docs: Sequence[dict[str, Any]]
    segs: Mapping[str, Sequence[tuple[str, str]]]
    specs: Sequence[ClaimSpec]
    verifier: RuleVerifier
    verification_id: str
    denied_handles: set[str] | None = None
    primary: bool = True


@dataclass(frozen=True, slots=True)
class ScenarioArtifacts:
    """All real-pipeline scenario outputs plus untruncated source contexts."""

    slots: dict[str, SlotSpec]
    authorized_contexts: tuple[dict[str, Any], ...]
    a02_access: ExchangeMaterialAccess
    a01_access: ExchangeMaterialAccess


def make_ctx_entry(
    doc_id: str, content: str, *, version: str = "v1"
) -> dict[str, str]:
    """Build one untruncated ``authorized_contexts`` manifest entry."""
    return {
        "doc_id": doc_id,
        "version": version,
        "version_source": "upstream",
        "content": content,
    }


def make_primary_slot(
    ids: tuple[str, str, str],
    answer_text: str,
    run: VerificationRun,
    *,
    output_revision: int = 1,
    material_access: ExchangeMaterialAccess | None = None,
) -> SlotSpec:
    """Build a standard collected primary initial V2 ``SlotSpec``."""
    slot_id, question_id, agent_slug = ids
    return SlotSpec(
        meta=SlotMeta(
            slot_id=slot_id,
            question_id=question_id,
            primary_output_revision=output_revision,
            agent_slug=agent_slug,
        ),
        answer_text=answer_text,
        run=run,
        bundle=run.bundle,
        material_access=material_access,
    )


async def run_checked(
    answer: FrozenAnswer,
    cfg: CheckInput,
    access: AccessContext,
) -> tuple[VerificationRun, ExchangeMaterialAccess]:
    """Run real verification pipeline and validate spans against answer."""
    mat_access = ExchangeMaterialAccess(
        cfg.segs, denied_handles=cfg.denied_handles
    )
    corpus = freeze_corpus(answer, cfg.docs, mat_access, access_scope=access)
    plan = make_plan(answer.agent, mode="all", access=access)
    fn = verify_primary_answer if cfg.primary else verify_answer
    run = await fn(
        answer,
        corpus,
        plan,
        access=mat_access,
        extractor=make_scripted_extractor(cfg.specs),
        verifier=cfg.verifier,
        access_context=access,
        options=CheckExecutionOptions(passages_per_task=12),
        verification_id=cfg.verification_id,
    )
    assert run.bundle is not None
    validate_against_answer(run.bundle, answer.text)
    return run, mat_access


async def _build_a01_a05(
    access: AccessContext,
) -> tuple[SlotSpec, ExchangeMaterialAccess, list[dict[str, Any]]]:
    text = (
        "OsSYN1 boosts root growth, and OsSYN1 blocks lodging [1]. "
        "OsSYN1 has no verified epigenetic mark. "
        "OsSYN1 halts grain filling under heat [2]."
    )
    p10_segs = [
        (f"p{idx}", f"Neutral background segment {idx} on rice physiology.")
        for idx in range(1, 11)
    ]
    p10_segs[8] = ("p9", A05_P9_TEXT)
    segs = {"hdl-a01-neg": [("p1", A01_DOC_TEXT)], "hdl-a05-10seg": p10_segs}
    c1, c2 = "OsSYN1 boosts root growth", "OsSYN1 blocks lodging"
    c4 = "OsSYN1 halts grain filling under heat"
    run, mat_access = await run_checked(
        make_v2_answer(
            ("exec-a01-a05", "msg-a01-a05", 1),
            text,
            "knowledge",
            (("[1]", "doc-a01-neg"), ("[2]", "doc-a05-10seg")),
        ),
        CheckInput(
            docs=[
                raw_doc("doc-a01-neg", "hdl-a01-neg", segs["hdl-a01-neg"]),
                raw_doc("doc-a05-10seg", "hdl-a05-10seg", p10_segs),
            ],
            segs=segs,
            specs=(
                ClaimSpec(c1, c1, citation_refs=("[1]",)),
                ClaimSpec(c2, c2, citation_refs=("[1]",)),
                ClaimSpec(
                    "OsSYN1 has no verified epigenetic mark",
                    "OsSYN1 has no verified epigenetic mark",
                ),
                ClaimSpec(
                    c4, c4, qualifiers=("heat",), citation_refs=("[2]",)
                ),
            ),
            verifier=RuleVerifier(
                by_claim_doc={
                    (c1, "doc-a01-neg"): "supports",
                    (c2, "doc-a01-neg"): "contradicts",
                },
                by_claim_doc_loc={(c4, "doc-a05-10seg", "p9"): "contradicts"},
            ),
            verification_id="ver-a01-a05",
        ),
        access,
    )
    contexts = [
        make_ctx_entry("doc-a01-neg", A01_DOC_TEXT),
        make_ctx_entry("doc-a05-10seg", "\n".join(s for _loc, s in p10_segs)),
    ]
    slot = make_primary_slot(
        ("slot_a01_a05", "Q-A01-A05", "knowledge"),
        text,
        run,
        material_access=mat_access,
    )
    return slot, mat_access, contexts


async def _run_supp_for_a02(
    a02_run: VerificationRun,
    a02_access: ExchangeMaterialAccess,
    access: AccessContext,
    claim_one: str,
) -> tuple[VerificationRun, dict[str, str]]:
    supp_text = "Authorized supplement confirms OsRDR1 preserves yield."
    supp_segs = {"hdl-supp-a": [("p1", supp_text)]}
    a02_access.add_segments(supp_segs)
    supp_ctx = make_access(
        perms=access.material_permissions, supplement_authorized=True
    )

    async def _supp_retriever(
        _p: Any, _c: Any, _pl: Any, _ctx: Any
    ) -> Sequence[Mapping[str, Any]]:
        return [
            raw_doc(
                "doc-supp-a",
                "hdl-supp-a",
                supp_segs["hdl-supp-a"],
                material=("paper", "supplement"),
            )
        ]

    supp_run = await run_supplement_verification(
        a02_run,
        make_plan("brief_gene", mode="all", supplement=True, access=supp_ctx),
        retriever=_supp_retriever,
        access=a02_access,
        verifier=RuleVerifier(
            by_claim_doc={(claim_one, "doc-supp-a"): "supports"}
        ),
        access_context=supp_ctx,
        protocol_approved=True,
        verification_id="ver-a10-supp",
    )
    assert supp_run.bundle is not None
    return supp_run, make_ctx_entry("doc-supp-a", supp_text)


async def _build_e1_slot(access: AccessContext) -> SlotSpec:
    e1_text = "OsDB1 maps to locus Os01g0177400 in the reference catalog."
    e1_claim = "OsDB1 maps to locus Os01g0177400"
    segs = {"hdl-db-e1": [("row:1", "Os01g0177400 database annotation.")]}
    e1_run, _ = await run_checked(
        make_v2_answer(("exec-e1-db", "msg-e1-db", 1), e1_text, "brief_gene"),
        CheckInput(
            docs=[
                raw_doc(
                    "db-ann-e1",
                    "hdl-db-e1",
                    [("row:1", "Os01g0177400 reference database annotation.")],
                    material=("database_annotation", "database"),
                )
            ],
            segs=segs,
            specs=(ClaimSpec(e1_claim, e1_claim),),
            verifier=RuleVerifier(default_relation="none"),
            verification_id="ver-e1-db",
        ),
        access,
    )
    return make_primary_slot(
        ("slot_e1_db_only", "Q-E1-DB", "brief_gene"), e1_text, e1_run
    )


async def _build_a02_e1_and_supplement(
    access: AccessContext,
) -> tuple[list[SlotSpec], ExchangeMaterialAccess, list[dict[str, Any]]]:
    a02_text = (
        "OsRDR1 preserves yield under salinity [1]. "
        "OsRDR1 triggers early flowering in maize [2]."
    )
    b_text = (
        "General salinity tolerance background with no early flowering data "
        "for OsRDR1 in maize."
    )
    d32_text = "Restricted salinity trial manuscript for OsRDR1."
    segs = {"hdl-d32": [("p1", d32_text)], "hdl-b-lit": [("p1", b_text)]}
    c1 = "OsRDR1 preserves yield under salinity"
    c2 = "OsRDR1 triggers early flowering in maize"
    a02_run, a02_access = await run_checked(
        make_v2_answer(
            ("exec-a02-d32", "msg-a02-d32", 1),
            a02_text,
            "brief_gene",
            (("[1]", "doc-d32-denied"), ("[2]", "doc-b-lit")),
        ),
        CheckInput(
            docs=[
                raw_doc("doc-d32-denied", "hdl-d32", segs["hdl-d32"]),
                raw_doc("doc-b-lit", "hdl-b-lit", segs["hdl-b-lit"]),
            ],
            segs=segs,
            specs=(
                ClaimSpec(
                    c1, c1, qualifiers=("salinity",), citation_refs=("[1]",)
                ),
                ClaimSpec(
                    c2, c2, qualifiers=("maize",), citation_refs=("[2]",)
                ),
            ),
            verifier=RuleVerifier(default_relation="none"),
            verification_id="ver-a02-d32",
            denied_handles={"hdl-d32"},
        ),
        access,
    )
    supp_run, supp_ctx_entry = await _run_supp_for_a02(
        a02_run, a02_access, access, c1
    )
    e1_slot = await _build_e1_slot(access)
    contexts = [
        make_ctx_entry("doc-b-lit", b_text),
        make_ctx_entry("doc-d32-denied", d32_text),
        supp_ctx_entry,
    ]
    supp_slot = SlotSpec(
        meta=SlotMeta(
            slot_id="slot_a10_supplement",
            question_id="Q-A02-D32",
            classification=("c3_v2", "rep-1", "supplement", "collected"),
            is_primary_slot=False,
            primary_output_revision=None,
            agent_slug="brief_gene",
        ),
        answer_text=a02_text,
        run=supp_run,
        bundle=supp_run.bundle,
    )
    a02_slot = make_primary_slot(
        ("slot_a02_d32", "Q-A02-D32", "brief_gene"),
        a02_text,
        a02_run,
        material_access=a02_access,
    )
    return [a02_slot, e1_slot, supp_slot], a02_access, contexts


async def build_core_scenarios(
    access: AccessContext,
) -> tuple[
    list[SlotSpec],
    list[dict[str, Any]],
    ExchangeMaterialAccess,
    ExchangeMaterialAccess,
]:
    """Build A01/A05, A02/D32, E1, and supplement scenarios."""
    a01_slot, a01_access, a01_ctx = await _build_a01_a05(access)
    a02_slots, a02_access, a02_ctx = await _build_a02_e1_and_supplement(access)
    return [a01_slot, *a02_slots], [*a01_ctx, *a02_ctx], a02_access, a01_access
