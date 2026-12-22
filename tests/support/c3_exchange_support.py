# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Support helpers driving real Bot C3 v2 runtime, HTTP, and client."""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final
from uuid import uuid4

import httpx

from mcp_client_phytomni.claim_reader import read_verified
from mcp_server_phytomni.agents.shared.claim_verification.recheck import (
    RecheckPrerequisiteError,
)
from mcp_server_phytomni.agents.shared.claim_verification.types import (
    AccessContext,
    VerificationRun,
)
from mcp_server_phytomni.contracts.claim_evidence import (
    AnswerIdentityV2,
    EvidenceBundle,
    EvidencePage,
    EvidenceRef,
    canonical_bundle_bytes,
    parse_bundle,
)
from mcp_server_phytomni.public_agent_catalog import public_agent_spec
from mcp_server_phytomni.runtime._execution_c3_http_v2 import (
    default_claim_evidence_storage_root,
)
from mcp_server_phytomni.runtime._execution_c3_recheck import (
    RecheckCallOptions,
    RecheckRuntime,
    execute_recheck_envelope,
)
from mcp_server_phytomni.runtime.claim_recheck_store import (
    ManifestRegistration,
    StoreBackedRecheckRegistry,
    compute_segment_digests,
)
from mcp_server_phytomni.runtime.claim_store import (
    ClaimEvidenceStore,
    PublishBinding,
)
from mcp_server_phytomni.runtime.execution_journal_v2 import ExecutionEventType
from mcp_server_phytomni.runtime.execution_runtime_contracts import (
    ClaimEvidencePublication,
    ExecutionCommand,
    ExecutionContext,
)
from mcp_server_phytomni.runtime.run_registry import (
    RunOutcome,
    RunRegistry,
    RunSpec,
)
from tests.server.test_c3_execution import (
    _build_runtime,
    _c3_outcome,
    _make_static_handler,
)
from tests.server.test_c3_execution_content import _build_test_app
from tests.support.c3_exchange_more import (
    build_a07_a08,
    build_s4_s5_s6,
    build_s19_large,
)
from tests.support.c3_exchange_scenarios import (
    OWNER_ID,
    TENANT_ID,
    RuleVerifier,
    ScenarioArtifacts,
    SlotMeta,
    SlotSpec,
    build_core_scenarios,
    make_access,
)
from tests.support.c3_exchange_security import (
    check_client_tampering_negatives,
    check_http_security_receipts,
    client_ref,
    ensure_dirs,
    open_client_api,
    verify_all_invalid_vectors,
    verify_controlled_file_over_16mib,
)
from tests.support.c3_store_helpers import MIB_16, MutableClock
from tests.support.http_fakes import open_asgi_client

G2_MANIFEST_SHA256: Final[str] = (
    "42256b0015f75e91e1ce9ef3236a4654595b23eb60b61e6b00cd4e3a2e1e1e38"
)
REQUIRED_SCENARIOS: Final[tuple[str, ...]] = (
    "A01",
    "A02",
    "A03",
    "A04",
    "A05",
    "A06",
    "A07",
    "A08",
    "A09",
    "A10",
    "A11",
    "A12",
    "S4",
    "S5",
    "S6",
    "S19",
    "S20",
    "S21",
)
_REPO_ROOT = Path(__file__).resolve().parents[2]
_PACK_DIR = _REPO_ROOT / "docs" / "contracts" / "claim-evidence" / "v2"
_PAIRED_SLOTS = frozenset(
    {
        "slot_a07_review_draft_rev1",
        "slot_a07_review_final_rev2",
        "slot_a08_s20_rev1",
        "slot_a08_s20_rev2",
    }
)


@dataclass(frozen=True, slots=True)
class _PublishEnv:
    db_path: Path
    c_store: ClaimEvidenceStore
    access: AccessContext


@dataclass(frozen=True, slots=True)
class _PageTarget:
    base: str
    headers: dict[str, str]
    bot_dir: Path


@dataclass(frozen=True, slots=True)
class _SlotArtifacts:
    bundle_rel: str
    sha_size: tuple[str, int]
    event_rel: str | None
    ref: EvidenceRef | None
    pages: tuple[list[str], dict[str, list[str]]] | None


@dataclass(frozen=True, slots=True)
class _PublishedBatch:
    refs: dict[str, EvidenceRef]
    events: dict[str, dict[str, Any]]
    d32_rejected: bool


def resolve_exchange_dir(
    tmp_path: Path, env_dir: str | None
) -> tuple[Path, bool]:
    """Return ``(exchange_root, is_joint_mode)`` blocking batch reuse."""
    if env_dir and env_dir.strip():
        root = Path(env_dir).resolve()
        manifest_path = root / "bot" / "bot_manifest.json"
        if manifest_path.exists():
            raise FileExistsError(
                f"refusing cross-batch reuse: {manifest_path} already exists"
            )
        return root, True
    return tmp_path / "exchange", False


def _verify_g2_lock() -> str:
    actual = hashlib.sha256(
        (_PACK_DIR / "MANIFEST.sha256").read_bytes()
    ).hexdigest()
    if actual != G2_MANIFEST_SHA256:
        raise RuntimeError(f"G2 manifest hash mismatch: {actual}")
    proc = subprocess.run(
        [
            "git",
            "log",
            "-1",
            "--format=%H",
            "--",
            "docs/contracts/claim-evidence/v2",
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip() or "unknown"


def _write_json_bytes(path: Path, raw: bytes) -> tuple[str, int]:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest(), len(raw)


def _dump_compact(obj: Any) -> bytes:
    return json.dumps(
        obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _agent_spec(slug: str) -> Any:
    spec = public_agent_spec(slug)
    assert spec is not None
    return spec


def _slot_identity(slot: SlotSpec) -> tuple[str, str, int]:
    assert slot.bundle is not None
    assert isinstance(slot.bundle.answer_identity, AnswerIdentityV2)
    aid = slot.bundle.answer_identity
    return aid.execution_id, aid.message_id, aid.output_revision


def _slot_outcome(slot: SlotSpec, access: AccessContext) -> Any:
    assert slot.bundle is not None
    _eid, _mid, rev = _slot_identity(slot)
    return _c3_outcome(
        slot.answer_text,
        slot.bundle,
        revision=rev,
        publication=ClaimEvidencePublication(
            bundle=slot.bundle, access=access, ttl_seconds=3600
        ),
    )


async def _publish_v2_slot(
    env: _PublishEnv, slot: SlotSpec
) -> tuple[EvidenceRef, dict[str, Any]]:
    exec_id, msg_id, _rev = _slot_identity(slot)
    runtime, _res, journal = _build_runtime(
        env.db_path,
        _make_static_handler(_slot_outcome(slot, env.access)),
        claim_store=env.c_store,
    )
    await runtime.start(
        owner=OWNER_ID,
        execution_id=exec_id,
        fingerprint_version=1,
        fingerprint=hashlib.sha256(exec_id.encode("utf-8")).hexdigest(),
        command=ExecutionCommand(
            agent_slug=slot.meta.agent_slug,
            arguments={
                "query": slot.meta.question_id,
                "__assistant_message_id": msg_id,
            },
        ),
        transport="http",
    )
    page = journal.list_events(exec_id, owner=OWNER_ID, limit=100)
    assert page is not None
    done = [
        item
        for item in page.items
        if item.type is ExecutionEventType.MESSAGE_COMPLETED
    ][-1]
    ref = journal.get_projection(exec_id, owner=OWNER_ID).claim_evidence_ref
    assert ref is not None
    return ref, done.to_public_dict()


def _collect_revision_events(
    journal: Any, exec_id: str
) -> dict[int, tuple[EvidenceRef, dict[str, Any]]]:
    page = journal.list_events(exec_id, owner=OWNER_ID, limit=100)
    assert page is not None
    by_rev: dict[int, tuple[EvidenceRef, dict[str, Any]]] = {}
    for ev in page.items:
        if ev.type is ExecutionEventType.MESSAGE_COMPLETED:
            pub = ev.to_public_dict()
            rev_num = int(pub["public_payload"]["output_revision"])
            ref = EvidenceRef.model_validate(
                pub["public_payload"]["claim_evidence_ref"]
            )
            by_rev[rev_num] = (ref, pub)
    return by_rev


def _build_second_ctx(
    reservations: Any, exec_id: str, fp: str, slug: str
) -> ExecutionContext:
    record = reservations.get(owner=OWNER_ID, execution_id=exec_id)
    return ExecutionContext(
        owner_ref=OWNER_ID,
        execution_id=exec_id,
        fingerprint_version=1,
        fingerprint=fp,
        agent=_agent_spec(slug),
        root_span_id=record.root_span_id,
        current_span_id=record.root_span_id,
        transport="http",
    )


async def _publish_two_revisions(
    env: _PublishEnv, pair: tuple[SlotSpec, SlotSpec]
) -> dict[str, tuple[EvidenceRef, dict[str, Any]]]:
    first, second = pair
    exec_id, msg_id, rev_first = _slot_identity(first)
    rev_second = _slot_identity(second)[2]
    fp = hashlib.sha256(exec_id.encode("utf-8")).hexdigest()
    cmd = ExecutionCommand(
        agent_slug=first.meta.agent_slug,
        arguments={
            "query": first.meta.question_id,
            "__assistant_message_id": msg_id,
        },
    )
    runtime, reservations, journal = _build_runtime(
        env.db_path,
        _make_static_handler(_slot_outcome(first, env.access)),
        claim_store=env.c_store,
    )
    await runtime.start(
        owner=OWNER_ID,
        execution_id=exec_id,
        fingerprint_version=1,
        fingerprint=fp,
        command=cmd,
        transport="http",
    )
    getattr(runtime, "_publish_outcome")(
        _build_second_ctx(reservations, exec_id, fp, second.meta.agent_slug),
        _slot_outcome(second, env.access),
        command=cmd,
        operation_token=f"rev-{rev_second}",
    )
    assert journal.get_projection(exec_id, owner=OWNER_ID).output_revision == 2
    by_rev = _collect_revision_events(journal, exec_id)
    return {
        first.slot_id: by_rev[rev_first],
        second.slot_id: by_rev[rev_second],
    }


async def _run_a10_recheck_and_negative(
    env: _PublishEnv, scenarios: ScenarioArtifacts
) -> tuple[SlotSpec, EvidenceRef, bool]:
    a01_slot = scenarios.slots["slot_a01_a05"]
    a02_slot = scenarios.slots["slot_a02_d32"]
    assert a01_slot.run is not None and a01_slot.run.corpus is not None
    assert a02_slot.run is not None and a02_slot.run.corpus is not None
    registry = StoreBackedRecheckRegistry(env.c_store, env.db_path)
    RunRegistry(str(env.db_path)).create_run(
        RunSpec("run-recheck-a01", OWNER_ID, "knowledge", "local"),
        outcome=RunOutcome(
            status="succeeded", result={"answer": a01_slot.answer_text}
        ),
    )
    registry.register_manifest(
        ManifestRegistration(
            source_id=str(a01_slot.run.verification_id),
            access=env.access,
            agent="knowledge",
            corpus=a01_slot.run.corpus,
            segment_digests=compute_segment_digests(
                a01_slot.run.corpus, scenarios.a01_access
            ),
        )
    )
    recheck_env = await execute_recheck_envelope(
        str(a01_slot.run.verification_id),
        env.access,
        RecheckRuntime(
            registry=registry,
            material_access_factory=lambda _a, _s: scenarios.a01_access,
            answer_loader=lambda _s, _a: a01_slot.answer_text,
            verifier=RuleVerifier(default_relation="supports"),
        ),
        RecheckCallOptions(
            expected_agent="knowledge", idempotency_key="idem-c3-ex-1"
        ),
    )
    assert recheck_env["record_kind"] == "recheck"
    assert (
        recheck_env["parent_verification_id"] == a01_slot.run.verification_id
    )
    recheck_ref = EvidenceRef.model_validate(
        recheck_env["claim_delivery"]["claim_evidence_ref"]
    )
    recheck_bundle = parse_bundle(
        b"".join(env.c_store.open_content(recheck_ref, env.access))
    )
    d32_rejected = await _assert_d32_recheck_rejected(
        registry, env.access, a02_slot, scenarios.a02_access
    )
    slot = SlotSpec(
        meta=SlotMeta(
            slot_id="slot_a10_recheck",
            question_id="Q-A01-A05",
            classification=("c3_v2", "rep-1", "recheck", "collected"),
            is_primary_slot=False,
            primary_output_revision=None,
        ),
        answer_text=a01_slot.answer_text,
        bundle=recheck_bundle,
    )
    return slot, recheck_ref, d32_rejected


async def _assert_d32_recheck_rejected(
    registry: StoreBackedRecheckRegistry,
    access: AccessContext,
    a02_slot: SlotSpec,
    a02_access: Any,
) -> bool:
    assert a02_slot.run is not None and a02_slot.run.corpus is not None
    registry.register_manifest(
        ManifestRegistration(
            source_id=str(a02_slot.run.verification_id),
            access=access,
            agent="brief_gene",
            corpus=a02_slot.run.corpus,
            segment_digests={},
        )
    )
    try:
        await execute_recheck_envelope(
            str(a02_slot.run.verification_id),
            access,
            RecheckRuntime(
                registry=registry,
                material_access_factory=lambda _a, _s: a02_access,
                answer_loader=lambda _s, _a: a02_slot.answer_text,
                verifier=RuleVerifier(default_relation="supports"),
            ),
            RecheckCallOptions(expected_agent="brief_gene"),
        )
    except RecheckPrerequisiteError as exc:
        assert exc.reason_code in {
            "recheck_source_inaccessible",
            "recheck_access_revoked",
        }
        return True
    raise AssertionError("expected D32 recheck to fail closed")


async def _save_pages(
    client: httpx.AsyncClient,
    target: _PageTarget,
    stem: str,
    base_query: str,
) -> list[str]:
    relpaths: list[str] = []
    cursor: str | None = None
    idx = 0
    while True:
        query = f"{target.base}?{base_query}"
        if cursor is not None:
            query += f"&cursor={cursor}"
        resp = await client.get(query, headers=target.headers)
        assert resp.status_code == 200
        raw_json = resp.json()
        page = EvidencePage.model_validate(raw_json)
        rel = f"pages/{stem}.{idx:03d}.json"
        _write_json_bytes(
            target.bot_dir / rel,
            json.dumps(raw_json, ensure_ascii=False, sort_keys=True).encode(
                "utf-8"
            ),
        )
        relpaths.append(rel)
        idx += 1
        if page.next_cursor is None:
            return relpaths
        cursor = page.next_cursor


async def _fetch_pages_and_verify_client(
    client: httpx.AsyncClient,
    ref: EvidenceRef,
    slot: SlotSpec,
    bot_dir: Path,
    sizes: tuple[int, int],
) -> tuple[list[str], dict[str, list[str]]]:
    assert slot.bundle is not None
    assert isinstance(ref.answer_identity, AnswerIdentityV2)
    base = (
        f"/v2/executions/{ref.answer_identity.execution_id}"
        f"/targets/artifact/{ref.id}/content"
    )
    headers = {"X-Phyto-Owner": OWNER_ID, "X-Phyto-Execution-Schema": "2"}
    resp = await client.get(base, headers=headers)
    assert resp.status_code == 200
    assert resp.content == canonical_bundle_bytes(slot.bundle)
    assert resp.headers["x-claim-evidence-sha256"] == ref.content_sha256
    assert resp.headers["x-claim-evidence-view-id"] == ref.view_id
    async with open_client_api(client) as api:
        streamed = await read_verified(
            client_ref(ref), api.claim_reader(), mode="stream"
        )
        assert streamed.content_sha256 == ref.content_sha256
        paged = await read_verified(
            client_ref(ref), api.claim_reader(), mode="page"
        )
        assert paged.claim_count == slot.bundle.claim_count
    target = _PageTarget(base=base, headers=headers, bot_dir=bot_dir)
    inv_relpaths = await _save_pages(
        client,
        target,
        f"{slot.slot_id}.inventory",
        f"view=inventory&page_size={sizes[0]}",
    )
    det_by_claim: dict[str, list[str]] = {}
    for claim in slot.bundle.claim_inventory:
        det_by_claim[claim.claim_id] = await _save_pages(
            client,
            target,
            f"{slot.slot_id}.detail.{claim.claim_id}",
            f"view=detail&claim_id={claim.claim_id}&page_size={sizes[1]}",
        )
    return inv_relpaths, det_by_claim


def _tally_bundle_metrics(bundle: EvidenceBundle) -> tuple[int, ...]:
    target = completed = e1_cnt = d32_cnt = orig_sup = orig_tot = 0
    for claim in bundle.claim_inventory:
        if not claim.in_target_scope:
            continue
        target += 1
        if claim.check_status == "complete":
            completed += 1
            if any(
                cit.accessibility == "inaccessible"
                for occ in claim.occurrences
                for cit in occ.original_citations
            ):
                d32_cnt += 1
        elif claim.check_status == "no_checkable_material":
            e1_cnt += 1
        for occ in claim.occurrences:
            for cit in occ.original_citations:
                orig_tot += 1
                orig_sup += int(cit.relation == "supports")
    null_rows = sum(
        1
        for row in bundle.claim_evidence
        if row.relation == "unsupported" and row.doc_id is None
    )
    empty = int(bundle.claim_count == 0 and bundle.row_count == 0)
    return (
        target,
        completed,
        e1_cnt,
        d32_cnt,
        orig_sup,
        orig_tot,
        empty,
        null_rows,
    )


def _compute_expected_metrics(
    records: list[dict[str, Any]],
    bundles_by_slot: dict[str, EvidenceBundle],
    supp_run: VerificationRun,
) -> dict[str, Any]:
    prim = [
        r
        for r in records
        if r["is_primary_slot"] and r["expected_state"] == "collected"
    ]
    totals = [0] * 8
    for rec in prim:
        delta = _tally_bundle_metrics(bundles_by_slot[rec["slot_id"]])
        totals = [cur + inc for cur, inc in zip(totals, delta, strict=True)]
    assert (
        supp_run.summary is not None and supp_run.summary.metrics is not None
    )
    pairing = supp_run.summary.metrics.pairing
    assert pairing is not None
    s19_raw = canonical_bundle_bytes(bundles_by_slot["slot_a09_s19_large"])
    return {
        "primary_sample_count": len(prim),
        "unverified_count": sum(
            1
            for r in records
            if r["is_primary_slot"] and r["expected_state"] == "unverified"
        ),
        "archived_count": sum(
            1
            for r in records
            if not r["is_primary_slot"] and r["record_kind"] == "initial"
        ),
        "supplement_count": sum(
            1 for r in records if r["record_kind"] == "supplement"
        ),
        "recheck_count": sum(
            1
            for r in records
            if not r["is_primary_slot"] and r["record_kind"] == "recheck"
        ),
        "target_in_scope_claims": totals[0],
        "workflow_completed_claims": totals[1],
        "e1_no_checkable_material_claims": totals[2],
        "d32_completed_claims": totals[3],
        "original_citation_supported": totals[4],
        "original_citation_total": totals[5],
        "paired_supplement_newly_supported": (
            pairing.paired_new_support_numerator
        ),
        "paired_supplement_denominator": pairing.paired_common_denominator,
        "s4_empty_sample_count": totals[6],
        "s5_unsupported_null_doc_rows": totals[7],
        "s19_bundle_size_bytes_gt_16384": len(s19_raw) > 16_384,
    }


def _record_entry(slot: SlotSpec, arts: _SlotArtifacts) -> dict[str, Any]:
    bundle = slot.bundle
    if bundle is not None:
        ans_id = bundle.answer_identity.model_dump(mode="json")
        scope = bundle.scope_summary
        mats = [m.model_dump(mode="json") for m in bundle.material_summary]
        deliv = "reference" if arts.ref is not None else "unavailable"
        unavail = None if arts.ref is not None else "not_published"
    else:
        assert slot.legacy_envelope is not None
        ans_id = slot.legacy_envelope.answer_identity.model_dump(mode="json")
        scope, mats = None, []
        deliv, unavail = "legacy_uncollected", "legacy_not_collected"
    return {
        "slot_id": slot.meta.slot_id,
        "question_id": slot.meta.question_id,
        "condition": slot.meta.condition,
        "replicate_id": slot.meta.replicate_id,
        "record_kind": slot.meta.record_kind,
        "expected_state": slot.meta.expected_state,
        "is_primary_slot": slot.meta.is_primary_slot,
        "primary_output_revision": slot.meta.primary_output_revision,
        "rebound_from": list(slot.rebound_from),
        "answer_text": slot.answer_text,
        "answer_identity": ans_id,
        "delivery_state": deliv,
        "unavailable_reason": unavail,
        "evidence_ref": (
            arts.ref.model_dump(mode="json") if arts.ref else None
        ),
        "v2_event_relpath": arts.event_rel,
        "bundle_relpath": arts.bundle_rel,
        "bundle_sha256": arts.sha_size[0],
        "bundle_size_bytes": arts.sha_size[1],
        "scope_summary": scope,
        "material_summary": mats,
        "inventory_page_relpaths": arts.pages[0] if arts.pages else [],
        "detail_pages_by_claim": arts.pages[1] if arts.pages else {},
    }


async def _build_all_scenarios(access: AccessContext) -> ScenarioArtifacts:
    core_slots, core_ctx, a02_access, a01_access = await build_core_scenarios(
        access
    )
    s456_slots, s456_ctx = await build_s4_s5_s6(access)
    a078_slots, a078_ctx = await build_a07_a08(access)
    s19_slot, s19_ctx = await build_s19_large(access)
    all_slots = [*core_slots, *s456_slots, *a078_slots, s19_slot]
    return ScenarioArtifacts(
        slots={slot.slot_id: slot for slot in all_slots},
        authorized_contexts=tuple([*core_ctx, *s456_ctx, *a078_ctx, *s19_ctx]),
        a02_access=a02_access,
        a01_access=a01_access,
    )


async def _publish_all_slots(
    env: _PublishEnv, scenarios: ScenarioArtifacts
) -> _PublishedBatch:
    refs: dict[str, EvidenceRef] = {}
    events: dict[str, dict[str, Any]] = {}
    for pair in (
        (
            scenarios.slots["slot_a07_review_draft_rev1"],
            scenarios.slots["slot_a07_review_final_rev2"],
        ),
        (
            scenarios.slots["slot_a08_s20_rev2"],
            scenarios.slots["slot_a08_s20_rev1"],
        ),
    ):
        for sid, (ref, ev) in (
            await _publish_two_revisions(env, pair)
        ).items():
            refs[sid], events[sid] = ref, ev
    for sid, slot in scenarios.slots.items():
        if (
            sid in _PAIRED_SLOTS
            or slot.bundle is None
            or sid == "slot_a10_supplement"
        ):
            continue
        refs[sid], events[sid] = await _publish_v2_slot(env, slot)
    recheck_slot, recheck_ref, d32_rej = await _run_a10_recheck_and_negative(
        env, scenarios
    )
    scenarios.slots[recheck_slot.slot_id] = recheck_slot
    refs[recheck_slot.slot_id] = recheck_ref
    supp_bundle = scenarios.slots["slot_a10_supplement"].bundle
    assert supp_bundle is not None
    refs["slot_a10_supplement"] = env.c_store.publish(
        supp_bundle, env.access, binding=PublishBinding(ttl_seconds=3600)
    )
    return _PublishedBatch(refs=refs, events=events, d32_rejected=d32_rej)


async def _roundtrip_pages_and_tamper(
    monkeypatch: Any,
    env: _PublishEnv,
    scenarios: ScenarioArtifacts,
    batch: _PublishedBatch,
    bot_dir: Path,
) -> tuple[
    dict[str, tuple[list[str], dict[str, list[str]]]], tuple[bool, bool]
]:
    pages_map: dict[str, tuple[list[str], dict[str, list[str]]]] = {}
    async with open_asgi_client(
        monkeypatch,
        _build_test_app(env.db_path, env.c_store, {OWNER_ID: env.access}),
        base_url="http://testserver",
    ) as client:
        for sid, ref in batch.refs.items():
            if sid in {"slot_a10_supplement", "slot_a10_recheck"}:
                continue
            sizes = (2, 6) if sid == "slot_a09_s19_large" else (50, 50)
            pages_map[sid] = await _fetch_pages_and_verify_client(
                client, ref, scenarios.slots[sid], bot_dir, sizes
            )
        tamper = await check_client_tampering_negatives(
            client,
            batch.refs["slot_a09_s19_large"],
            batch.refs["slot_a08_s20_rev1"],
            batch.refs["slot_a08_s20_rev2"],
        )
    return pages_map, tamper


def _write_slot_records(
    scenarios: ScenarioArtifacts,
    batch: _PublishedBatch,
    pages_map: dict[str, tuple[list[str], dict[str, list[str]]]],
    bot_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, EvidenceBundle]]:
    records: list[dict[str, Any]] = []
    bundles_by_slot: dict[str, EvidenceBundle] = {}
    for sid, slot in scenarios.slots.items():
        if slot.bundle is not None:
            raw = canonical_bundle_bytes(slot.bundle)
            bundles_by_slot[sid] = slot.bundle
        else:
            assert slot.legacy_envelope is not None
            raw = _dump_compact(slot.legacy_envelope.model_dump(mode="json"))
        b_rel = f"bundles/{sid}.json"
        sha_size = _write_json_bytes(bot_dir / b_rel, raw)
        ev_rel: str | None = None
        if sid in batch.events:
            ev_rel = f"events/{sid}.event.json"
            _write_json_bytes(
                bot_dir / ev_rel, _dump_compact(batch.events[sid])
            )
        records.append(
            _record_entry(
                slot,
                _SlotArtifacts(
                    bundle_rel=b_rel,
                    sha_size=sha_size,
                    event_rel=ev_rel,
                    ref=batch.refs.get(sid),
                    pages=pages_map.get(sid),
                ),
            )
        )
    return records, bundles_by_slot


async def _build_security_receipts(
    monkeypatch: Any,
    work_dir: Path,
    review_run: VerificationRun,
    d32_rejected: bool,
    tamper: tuple[bool, bool],
) -> dict[str, Any]:
    http_sec = await check_http_security_receipts(
        monkeypatch, work_dir / "sec", review_run
    )
    big = await verify_controlled_file_over_16mib(
        work_dir / "big", monkeypatch
    )
    return {
        **http_sec,
        "d32_recheck_rejected": d32_rejected,
        "controlled_file_over_16mib_verified": bool(
            big["size_bytes"] > MIB_16
            and big["sqlite_inline_rows"] == 0
            and big["controlled_file_exists"]
            and big["sha256_matched"]
        ),
        "client_read_verified_last_page_swap_rejected": tamper[0],
        "client_cross_revision_splice_rejected": tamper[1],
        "s21_invalid_vectors_rejected": verify_all_invalid_vectors(),
    }


def _open_publish_env(work_dir: Path) -> _PublishEnv:
    db_path = work_dir / "exchange.db"
    return _PublishEnv(
        db_path=db_path,
        c_store=ClaimEvidenceStore(
            db_path,
            default_claim_evidence_storage_root(db_path),
            clock=MutableClock(),
        ),
        access=make_access(owner_id=OWNER_ID, tenant_id=TENANT_ID),
    )


async def run_bot_exchange(
    exchange_root: Path,
    work_dir: Path,
    monkeypatch: Any,
    *,
    batch_run_id: str | None = None,
) -> dict[str, Any]:
    """Execute real Bot C3 v2 paths and write the read-only bot exchange."""
    bot_dir = exchange_root / "bot"
    ensure_dirs(bot_dir, work_dir)
    env = _open_publish_env(work_dir)
    scenarios = await _build_all_scenarios(env.access)
    batch = await _publish_all_slots(env, scenarios)
    pages_map, tamper = await _roundtrip_pages_and_tamper(
        monkeypatch, env, scenarios, batch, bot_dir
    )
    records, bundles = _write_slot_records(
        scenarios, batch, pages_map, bot_dir
    )
    rvw_run = scenarios.slots["slot_a07_review_draft_rev1"].run
    supp_run = scenarios.slots["slot_a10_supplement"].run
    assert rvw_run is not None and supp_run is not None
    manifest: dict[str, Any] = {
        "schema_version": 2,
        "batch_run_id": batch_run_id or f"c3-run-{uuid4().hex[:12]}",
        "g2_def_sha": _verify_g2_lock(),
        "g2_manifest_sha256": G2_MANIFEST_SHA256,
        "scenarios_verified": list(REQUIRED_SCENARIOS),
        "records": records,
        "authorized_contexts": list(scenarios.authorized_contexts),
        "s20_out_of_order_events": {
            "execution_id": "exec-a08-s20",
            "message_id": "msg-a08-s20",
            "arrival_event_relpaths": [
                "events/slot_a08_s20_rev2.event.json",
                "events/slot_a08_s20_rev1.event.json",
            ],
            "active_revision": 2,
            "archived_revision": 1,
        },
        "expected_metrics": _compute_expected_metrics(
            records, bundles, supp_run
        ),
        "security_receipts": await _build_security_receipts(
            monkeypatch, work_dir, rvw_run, batch.d32_rejected, tamper
        ),
    }
    _write_json_bytes(
        bot_dir / "bot_manifest.json",
        json.dumps(
            manifest, ensure_ascii=False, indent=2, sort_keys=True
        ).encode("utf-8"),
    )
    return manifest


__all__ = [
    "G2_MANIFEST_SHA256",
    "REQUIRED_SCENARIOS",
    "resolve_exchange_dir",
    "run_bot_exchange",
    "verify_controlled_file_over_16mib",
]
