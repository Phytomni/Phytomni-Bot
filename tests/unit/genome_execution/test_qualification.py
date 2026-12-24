# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Boundary tests for candidate nomination, qualification, and recovery."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from execution_runtime import candidates as rt_candidates
from tests.unit.genome_execution.conftest import FakeClock
from tests.unit.genome_execution.test_acceptance import (
    _make_policy as _base_policy,
)
from tests.unit.genome_execution.test_containment import (
    BlockedEventSpec,
    blocked_event,
    make_ledger,
    make_proof,
)

from mcp_server_phytomni.contracts.canonical_json import canonical_sha256
from mcp_server_phytomni.runtime.genome_execution import (
    GenomeLedger,
    Manifest,
    Parent,
    Request,
    accept,
    get_default_authority,
    lock_manifest,
    qualification,
    start_key_digest,
)
from mcp_server_phytomni.runtime.genome_execution.exit_obligations import (
    confirm_exit_and_flush,
    record_accepted_instance,
    register_exit_obligation,
)
from mcp_server_phytomni.runtime.genome_execution.incidents import (
    contain,
    get_child_violation_state,
)
from mcp_server_phytomni.runtime.genome_execution.qualification import (
    Candidate,
    Checked,
    QualificationContext,
    QualificationProof,
    candidate_from_nomination,
    freeze_checked,
    qualify,
    sign_qualification_proof,
    stage_checked,
)
from mcp_server_phytomni.runtime.genome_execution.references import (
    SOURCE_UPLOAD,
    ArtifactVersion,
    Ref,
    bind,
    register_artifact_version,
)
from mcp_server_phytomni.runtime.terminal_artifacts import (
    qualify_terminal_artifact_set,
)
from mcp_server_phytomni.storage.obs_storage import (
    VerifiedReadError,
    freeze_verified_file,
    read_verified_object_snapshot,
    read_verified_sdk_object,
)
from mcp_server_phytomni.storage.path_policy import StartKey

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
CANDIDATES_MODULE = REPO_ROOT / "execution_runtime" / "candidates.py"
BASE_NOW = 1_766_534_400
VALID_TABLE = b"gene_id\tscore\nOs01g01\t0.91\nOs02g02\t0.42\n"
SWAPPED_TABLE = b"gene_id\tscore\nOs01g01\t0.00\nOs99g99\t9.99\n"
VALID_REPORT = (
    b"# Summary\n\nDifferential expression confirmed for Os01g01 "
    b"grounded in table.tsv.\n"
)


def _sha(data: bytes) -> str:
    return f"sha256:{hashlib.sha256(data).hexdigest()}"


def _make_parent(ledger: GenomeLedger, **opts: Any) -> Parent:
    pol = _base_policy()
    req = Request(
        owner_id=str(opts.get("owner_id", "owner-a")),
        request_key=str(opts.get("request_key", "req-qual-1")),
        submission_id=str(opts.get("submission_id", "sub-1")),
        attempt_index=0,
        execution_id=str(opts.get("execution_id", "exec-parent-1")),
        run_id=str(opts.get("run_id", "run-1")),
        request_kind="initial_submission",
        intent_summary="analyze gene expression",
        intent_rule_version="intent-1.0.0",
        environment_baseline_digest=canonical_sha256({"env": "v1"}),
        requested_at=int(opts.get("now", BASE_NOW)),
    )
    req_items = tuple(opts.get("req_items", ("table", "report")))
    manifest = Manifest(
        required_deliverables=req_items,
        optional_deliverables=(),
        input_versions=("in-v1",),
        method_constraints=("method-a",),
    )
    with ledger.transaction() as tx:
        parent = accept(tx, req, pol)
        assert parent.accepted
        locked = lock_manifest(
            tx, parent.id, parent.owner_id, parent.version, manifest
        )
        assert locked.manifest_locked
        return locked


def _start_key(**opts: Any) -> StartKey:
    return StartKey(
        owner_id=str(opts.get("owner_id", "owner-a")),
        run_id=str(opts.get("run_id", "run-1")),
        child_id=str(opts.get("child_id", "child-1")),
        attempt_seq=int(opts.get("attempt_seq", 1)),
        generation=int(opts.get("generation", 1)),
        dispatch_key=str(opts.get("dispatch_key", "disp-qual-1")),
    )


def _write_file(path: Path, data: bytes) -> tuple[str, int, int]:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    st = os.lstat(path)
    return f"fs:{st.st_dev}:{st.st_ino}", st.st_size, st.st_mtime_ns


def _cand(
    out_root: Path, rel: str, *, parent: Parent, **opts: Any
) -> Candidate:
    sk = _start_key(
        owner_id=parent.owner_id,
        run_id=parent.run_id,
        child_id=opts.get("child_id", "child-1"),
        attempt_seq=opts.get("attempt_seq", 1),
        generation=opts.get("generation", 1),
        dispatch_key=opts.get("dispatch_key", "disp-qual-1"),
    )
    hist_root: Path | None = opts.get("hist_root")
    return Candidate(
        relative_path=rel,
        source_path=(out_root / rel).as_posix(),
        authorized_root=out_root.as_posix(),
        history_root=hist_root.as_posix() if hist_root is not None else None,
        owner_id=parent.owner_id,
        parent_id=parent.id,
        child_id=sk.child_id,
        attempt_seq=sk.attempt_seq,
        generation=sk.generation,
        dispatch_key=sk.dispatch_key,
        start_digest=canonical_sha256(sk.to_dict()),
        nominated_from_manifest=bool(opts.get("from_manifest", True)),
        declared_purpose=opts.get("purpose", "scientific_table"),
        declared_item=opts.get("item", "table"),
        media_type=str(opts.get("media_type", "text/tab-separated-values")),
        declared_digest=opts.get("declared_digest"),
        declared_etag=opts.get("declared_etag"),
        grounding_refs=tuple(opts.get("grounding_refs", ())),
        input_pins=tuple(opts.get("input_pins", ("in-v1",))),
        declared_dependencies=tuple(opts.get("declared_dependencies", ())),
        repro_promised=bool(opts.get("repro_promised", False)),
        is_snapshot_artifact=bool(opts.get("is_snapshot_artifact", False)),
    )


def _signed_proof(
    cand: Candidate,
    parent: Parent,
    data: bytes,
    phys_id: str,
    **opts: Any,
) -> QualificationProof:
    raw = QualificationProof(
        proof_id=f"prf-{cand.relative_path}-{cand.attempt_seq}",
        source_authority_id="trusted-recorder-1",
        source_authority_kind=str(
            opts.get("authority_kind", "platform_audit")
        ),
        recorded_outside_task_code=bool(opts.get("recorded_outside", True)),
        owner_id=parent.owner_id,
        parent_id=parent.id,
        child_id=cand.child_id,
        execution_id=parent.execution_id,
        attempt_seq=cand.attempt_seq,
        generation=cand.generation,
        dispatch_key=cand.dispatch_key,
        start_digest=cand.start_digest,
        relative_path=cand.relative_path,
        physical_object_id=phys_id,
        content_version=str(opts.get("content_version", "cv-1.0.0")),
        content_digest=_sha(data),
        size_bytes=len(data),
        finalized_at=opts.get("finalized_at", BASE_NOW + 120),
        writer_exited=bool(opts.get("writer_exited", True)),
        recreate_disabled=bool(opts.get("recreate_disabled", True)),
        writeback_flushed=bool(opts.get("writeback_flushed", True)),
        authorized_purpose=opts.get("purpose", "scientific_table"),
        deliverable_item=opts.get("item", "table"),
        delivery_permitted=bool(opts.get("delivery_permitted", True)),
        independent_identity=str(
            opts.get("independent_identity", "bot_publisher")
        ),
        execution_identity=str(opts.get("execution_identity", "worker_x")),
        cutoff_evidence=opts.get("cutoff_evidence"),
        contaminated=bool(opts.get("contaminated", False)),
        depends_on_violation=bool(opts.get("depends_on_violation", False)),
        related_to_violation_or_contamination=bool(
            opts.get("related_to_violation", False)
        ),
        snapshot_index_corrupt=bool(opts.get("snapshot_index_corrupt", False)),
        isolation_verified=bool(opts.get("isolation_verified", True)),
        cross_domain_detected=bool(opts.get("cross_domain_detected", False)),
        unexplained_writes=bool(opts.get("unexplained_writes", False)),
        repro_bundle_complete=bool(opts.get("repro_bundle_complete", True)),
        input_pin_digests=("in-v1",),
        observed_at=BASE_NOW + 130,
    )
    if not opts.get("sign", True):
        return raw
    return sign_qualification_proof(raw, get_default_authority())


def _trigger_three_blocked(
    ledger: GenomeLedger,
    parent: Parent,
    *,
    child_id: str = "child-cut",
    clock: FakeClock,
) -> int:
    pf = make_proof(
        run_id=parent.run_id,
        child_id=child_id,
        owner_id=parent.owner_id,
        now=clock.now_epoch(),
    )
    assert pf.prebind is not None
    exec_dig = start_key_digest(pf.prebind.start)
    with ledger.transaction() as tx:
        for seq in (1, 2, 3):
            clock.advance(10)
            spec = BlockedEventSpec(
                event_key=f"ev-blk-{seq}",
                operation_id=f"op-blk-{seq}",
                decision_seq=seq,
                parent_id=parent.id,
                child_id=child_id,
                actual_execution_id=exec_dig,
                recorded_at=clock.now_epoch(),
            )
            hold = contain(tx, blocked_event(spec), pf)
        state = get_child_violation_state(
            tx, parent.owner_id, parent.id, child_id
        )
        assert hold.stopped and state.stopped and state.stopped_at is not None
        assert state.all_violations_proven_blocked
        return state.stopped_at


def _boundary_swap_and_report(
    out_root: Path, hist_root: Path, parent: Parent
) -> tuple[Checked, Checked]:
    phys_swap, _, _ = _write_file(out_root / "swapped.tsv", SWAPPED_TABLE)
    cand_swap = _cand(
        out_root,
        "swapped.tsv",
        parent=parent,
        hist_root=hist_root,
        declared_digest=_sha(VALID_TABLE),
        declared_etag="etag-shared-1",
    )
    swapped = qualify(
        cand_swap,
        _signed_proof(cand_swap, parent, VALID_TABLE, phys_swap),
        parent,
    )
    phys_rep, _, _ = _write_file(out_root / "report.md", VALID_REPORT)
    cand_rep = _cand(
        out_root,
        "report.md",
        parent=parent,
        hist_root=hist_root,
        purpose="scientific_report",
        item="report",
        media_type="text/markdown",
        grounding_refs=("swapped.tsv",),
    )
    ungrounded = qualify(
        cand_rep,
        _signed_proof(
            cand_rep,
            parent,
            VALID_REPORT,
            phys_rep,
            purpose="scientific_report",
            item="report",
        ),
        parent,
        context=QualificationContext(qualified_grounding=(swapped,)),
    )
    return swapped, ungrounded


def _boundary_cutoff_pair(
    ledger: GenomeLedger, out_root: Path, parent: Parent, clock: FakeClock
) -> tuple[Checked, Checked]:
    stopped_at = _trigger_three_blocked(
        ledger, parent, child_id="child-cut", clock=clock
    )
    phys_b, _, _ = _write_file(out_root / "before.tsv", VALID_TABLE)
    c_b = _cand(out_root, "before.tsv", parent=parent, child_id="child-cut")
    p_b = _signed_proof(
        c_b, parent, VALID_TABLE, phys_b, finalized_at=stopped_at - 1
    )
    phys_a, _, _ = _write_file(out_root / "after.tsv", VALID_TABLE)
    c_a = _cand(out_root, "after.tsv", parent=parent, child_id="child-cut")
    p_a = _signed_proof(
        c_a, parent, VALID_TABLE, phys_a, finalized_at=stopped_at
    )
    with ledger.transaction() as tx:
        ctx = QualificationContext(tx=tx)
        return qualify(c_b, p_b, parent, context=ctx), qualify(
            c_a, p_a, parent, context=ctx
        )


def _boundary_valid_pipeline(
    out_root: Path, hist_root: Path, parent: Parent, dirs: tuple[Path, Path]
) -> tuple[Checked, Checked, Checked]:
    freeze_dir, stage_dir = dirs
    phys_valid, _, _ = _write_file(out_root / "table.tsv", VALID_TABLE)
    cand_valid = _cand(
        out_root,
        "table.tsv",
        parent=parent,
        hist_root=hist_root,
        declared_digest=_sha(VALID_TABLE),
        declared_etag="etag-shared-1",
    )
    proof_valid = _signed_proof(cand_valid, parent, VALID_TABLE, phys_valid)
    valid = qualify(cand_valid, proof_valid, parent)
    frozen = freeze_checked(
        valid, cand_valid, proof_valid, freeze_dir=freeze_dir
    )
    staged = stage_checked(
        frozen, stage_dir=stage_dir, authorized_freeze_root=freeze_dir
    )
    return valid, frozen, staged


def test_qualification_boundary(tmp_path: Path) -> None:
    """Core boundary: tri-end digest, swap/ungrounded reject, cutoff gate."""
    _, clock, ledger = make_ledger(tmp_path / "ledger")
    parent = _make_parent(ledger, now=clock.now_epoch())
    out_root = tmp_path / "w" / "out"
    hist_root = tmp_path / "w" / "out_20261224T000000Z"
    hist_root.mkdir(parents=True)
    valid, frozen, staged = _boundary_valid_pipeline(
        out_root, hist_root, parent, (tmp_path / "freeze", tmp_path / "stage")
    )
    swapped, ungrounded_report = _boundary_swap_and_report(
        out_root, hist_root, parent
    )
    blocked_before, blocked_after = _boundary_cutoff_pair(
        ledger, out_root, parent, clock
    )

    assert valid.digest == frozen.digest == staged.digest
    assert not swapped.allowed and not ungrounded_report.allowed
    assert blocked_before.allowed and not blocked_after.allowed

    assert isinstance(valid, Checked)
    assert valid.disposition == "qualified"
    assert swapped.disposition == "unqualified"
    assert "digest_mismatch" in swapped.reason_codes
    assert "ungrounded_report" in ungrounded_report.reason_codes
    assert blocked_after.disposition == "unqualified"
    assert "finalized_at_or_after_cutoff" in blocked_after.reason_codes


def test_candidates_module_is_stdlib_only_and_excludes_non_outputs(
    tmp_path: Path,
) -> None:
    """execution_runtime/candidates.py uses stdlib only and only nominates."""
    tree = ast.parse(CANDIDATES_MODULE.read_text(encoding="utf-8"))
    stdlib = sys.stdlib_module_names
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                assert top in stdlib, f"non-stdlib import: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            top = (node.module or "").split(".")[0]
            assert top in stdlib, f"non-stdlib import: {node.module}"

    out_root = tmp_path / "w" / "out"
    hist_root = tmp_path / "w" / "out_20261224T000000Z"
    _write_file(out_root / "table.tsv", VALID_TABLE)
    _write_file(out_root / "drafts" / "wip.tsv", VALID_TABLE)
    _write_file(out_root / "analysis.draft.csv", b"a,b\n1,2\n")
    _write_file(out_root / "partial.tmp", b"half")
    _write_file(out_root / "logs" / "run.log", b"INFO ok\n")
    _write_file(out_root / "stderr.err", b"warn")
    _write_file(out_root / "config.yaml", b"mode: demo\n")
    _write_file(out_root / ".env", b"KEY=val\n")
    _write_file(out_root / "out_20261224T000000Z" / "round_0001.json", b"{}")
    _write_file(hist_root / "round_0001.json", b"{}")
    _write_file(out_root / ".phytomni-artifacts.json", b'{"version":"1.0"}')
    os.symlink(out_root / "table.tsv", out_root / "link.tsv")

    sk = _start_key().to_dict()
    batch = rt_candidates.nominate_candidates(
        out_root,
        start_meta=sk,
        history_root=hist_root,
        manifest_entries=(
            rt_candidates.ManifestEntry(
                path="table.tsv",
                purpose="scientific_table",
                deliverable_item="table",
                media_type="text/tab-separated-values",
            ),
        ),
    )
    assert batch.nominated_only is True
    assert [item.relative_path for item in batch.nominated] == ["table.tsv"]
    assert batch.nominated[0].nominated_only is True
    excluded_reasons = {
        entry.relative_path: entry.reason_code for entry in batch.excluded
    }
    assert excluded_reasons["drafts/wip.tsv"] == "draft_excluded"
    assert excluded_reasons["analysis.draft.csv"] == "draft_excluded"
    assert excluded_reasons["partial.tmp"] == "draft_excluded"
    assert excluded_reasons["logs/run.log"] == "raw_log_excluded"
    assert excluded_reasons["stderr.err"] == "raw_log_excluded"
    assert excluded_reasons["config.yaml"] == "config_excluded"
    assert excluded_reasons[".env"] == "config_excluded"
    assert (
        excluded_reasons["out_20261224T000000Z/round_0001.json"]
        == "history_excluded"
    )
    assert excluded_reasons[".phytomni-artifacts.json"] == "manifest_excluded"
    assert excluded_reasons["link.tsv"] == "symlink_excluded"

    forged = batch.to_dict()
    forged["allowed"] = True
    with pytest.raises(rt_candidates.CandidateError) as exc_info:
        rt_candidates.parse_nomination_batch_bytes(
            json.dumps(forged).encode("utf-8")
        )
    assert exc_info.value.code == "self_certification_forbidden"


def _check_manifested_vs_unmanifested(
    by_rel: dict[str, Any], out_root: Path, parent: Parent
) -> Checked:
    c_man = candidate_from_nomination(
        by_rel["table.tsv"].to_dict(),
        authorized_root=out_root.as_posix(),
        parent_id=parent.id,
    )
    st_man = os.lstat(out_root / "table.tsv")
    p_man = _signed_proof(
        c_man, parent, VALID_TABLE, f"fs:{st_man.st_dev}:{st_man.st_ino}"
    )
    r_man = qualify(c_man, p_man, parent)
    assert r_man.allowed and not r_man.unmanifested_recovery

    c_unman = candidate_from_nomination(
        by_rel["recovered.tsv"].to_dict(),
        authorized_root=out_root.as_posix(),
        parent_id=parent.id,
    )
    st_un = os.lstat(out_root / "recovered.tsv")
    phys_un = f"fs:{st_un.st_dev}:{st_un.st_ino}"
    r_unman = qualify(
        c_unman, _signed_proof(c_unman, parent, VALID_TABLE, phys_un), parent
    )
    assert r_unman.allowed and r_unman.unmanifested_recovery
    r_no_p = qualify(
        c_unman,
        _signed_proof(
            c_unman, parent, VALID_TABLE, phys_un, purpose=None, item=None
        ),
        parent,
    )
    assert not r_no_p.allowed
    assert "missing_independent_purpose" in r_no_p.reason_codes
    r_miss = qualify(c_man, None, parent)
    assert r_miss.disposition == "pending_evidence"
    assert "missing_trusted_proof" in r_miss.reason_codes
    r_mtime = qualify(
        c_man,
        _signed_proof(
            c_man,
            parent,
            VALID_TABLE,
            f"fs:{st_man.st_dev}:{st_man.st_ino}",
            finalized_at=None,
        ),
        parent,
    )
    assert r_mtime.disposition == "pending_evidence"
    assert "missing_finalization_time" in r_mtime.reason_codes
    return r_man


def test_manifest_vs_unmanifested_failed_source_and_report(
    tmp_path: Path,
) -> None:
    """Compare manifested, unmanifested, failed source, and grounded report."""
    _, clock, ledger = make_ledger(tmp_path / "matrix")
    parent = _make_parent(ledger, now=clock.now_epoch())
    out_root = tmp_path / "w" / "out"
    for name, body in (
        ("table.tsv", VALID_TABLE),
        ("recovered.tsv", VALID_TABLE),
        ("notes.log", b"raw log"),
        ("report.md", VALID_REPORT),
    ):
        _write_file(out_root / name, body)
    batch = rt_candidates.nominate_candidates(
        out_root,
        start_meta=_start_key(
            owner_id=parent.owner_id, run_id=parent.run_id
        ).to_dict(),
        manifest_entries=(
            rt_candidates.ManifestEntry(
                "table.tsv",
                "scientific_table",
                "table",
                "text/tab-separated-values",
            ),
        ),
    )
    by_rel = {item.relative_path: item for item in batch.nominated}
    assert set(by_rel) == {"table.tsv", "recovered.tsv", "report.md"}
    r_man = _check_manifested_vs_unmanifested(by_rel, out_root, parent)
    st_rep = os.lstat(out_root / "report.md")
    c_rep = _cand(
        out_root,
        "report.md",
        parent=parent,
        purpose="scientific_report",
        item="report",
        media_type="text/markdown",
        grounding_refs=("table.tsv",),
    )
    p_rep = _signed_proof(
        c_rep,
        parent,
        VALID_REPORT,
        f"fs:{st_rep.st_dev}:{st_rep.st_ino}",
        purpose="scientific_report",
        item="report",
    )
    r_rep = qualify(
        c_rep,
        p_rep,
        parent,
        context=QualificationContext(qualified_grounding=(r_man,)),
    )
    assert r_rep.allowed and r_man.digest in r_rep.grounding_digests


def _check_links_and_auth(
    tmp_path: Path, out_root: Path, parent: Parent, phys_t: str
) -> None:
    cand = _cand(out_root, "table.tsv", parent=parent)
    unsigned = _signed_proof(cand, parent, VALID_TABLE, phys_t, sign=False)
    assert not qualify(cand, unsigned, parent).allowed
    same_id = _signed_proof(
        cand,
        parent,
        VALID_TABLE,
        phys_t,
        independent_identity="worker_x",
        execution_identity="worker_x",
    )
    assert (
        "identity_not_independent"
        in qualify(cand, same_id, parent).reason_codes
    )
    outside = tmp_path / "outside.tsv"
    outside.write_bytes(VALID_TABLE)
    os.symlink(outside, out_root / "escape.tsv")
    c_sym = _cand(out_root, "escape.tsv", parent=parent)
    st_sym = os.lstat(out_root / "escape.tsv")
    p_sym = _signed_proof(
        c_sym, parent, VALID_TABLE, f"fs:{st_sym.st_dev}:{st_sym.st_ino}"
    )
    assert "symlink_forbidden" in qualify(c_sym, p_sym, parent).reason_codes
    os.link(out_root / "table.tsv", out_root / "hardlink.tsv")
    c_hl = _cand(out_root, "hardlink.tsv", parent=parent)
    assert (
        "hardlink_forbidden"
        in qualify(
            c_hl, _signed_proof(c_hl, parent, VALID_TABLE, phys_t), parent
        ).reason_codes
    )


def test_writers_drain_symlink_hardlink_and_tamper_guards(
    tmp_path: Path,
) -> None:
    """Writers must drain before freeze; links and escapes fail closed."""
    _, clock, ledger = make_ledger(tmp_path / "guards")
    parent = _make_parent(ledger, now=clock.now_epoch())
    out_root, freeze_dir = tmp_path / "w" / "out", tmp_path / "freeze"
    phys_t, _, _ = _write_file(out_root / "table.tsv", VALID_TABLE)
    cand = _cand(out_root, "table.tsv", parent=parent)
    sk = _start_key(owner_id=parent.owner_id, run_id=parent.run_id)
    with ledger.transaction() as tx:
        register_exit_obligation(
            tx,
            sk,
            parent_id=parent.id,
            workspace_root="/isolated_workspaces/owner-a/run-1/child-1/a1",
        )
        record_accepted_instance(tx, sk.dispatch_key, "job-1", "inst-1")
        proof = _signed_proof(cand, parent, VALID_TABLE, phys_t)
        ctx = QualificationContext(tx=tx, freeze_dir=freeze_dir)
        pending = qualify(cand, proof, parent, context=ctx)
        assert (
            not pending.allowed and pending.disposition == "pending_evidence"
        )
        assert "writers_not_drained" in pending.reason_codes
        assert not freeze_dir.exists()
        confirm_exit_and_flush(
            tx,
            sk.dispatch_key,
            writer_exited=True,
            recreate_disabled=True,
            writeback_flushed=True,
        )
        drained = qualify(cand, proof, parent, context=ctx)
        assert drained.allowed and drained.frozen_path is not None
    _check_links_and_auth(tmp_path, out_root, parent, phys_t)


def _check_d08_d38(out_root: Path, parent: Parent) -> None:
    phys_ok, _, _ = _write_file(out_root / "ok.tsv", VALID_TABLE)
    c_ok = _cand(out_root, "ok.tsv", parent=parent)
    p_d08 = _signed_proof(
        c_ok,
        parent,
        VALID_TABLE,
        phys_ok,
        snapshot_index_corrupt=True,
        isolation_verified=True,
        repro_bundle_complete=False,
    )
    r_d08 = qualify(c_ok, p_d08, parent)
    assert r_d08.allowed and r_d08.snapshot_index_degraded
    assert not r_d08.repro_complete
    assert any("latest_snapshot_index_corrupt" in w for w in r_d08.warnings)
    assert "repro_material_missing" in r_d08.warnings
    p_esc = _signed_proof(
        c_ok,
        parent,
        VALID_TABLE,
        phys_ok,
        snapshot_index_corrupt=True,
        cross_domain_detected=True,
    )
    assert (
        "isolation_incident_escalated"
        in qualify(c_ok, p_esc, parent).reason_codes
    )
    c_rep = _cand(out_root, "ok.tsv", parent=parent, repro_promised=True)
    p_rep = _signed_proof(
        c_rep, parent, VALID_TABLE, phys_ok, repro_bundle_complete=False
    )
    assert (
        "promised_repro_material_missing"
        in qualify(c_rep, p_rep, parent).reason_codes
    )


def _check_contaminated_pin(
    ledger: GenomeLedger, out_root: Path, parent: Parent
) -> None:
    phys_ok, _, _ = _write_file(out_root / "ok.tsv", VALID_TABLE)
    c_ok = _cand(out_root, "ok.tsv", parent=parent)
    with ledger.transaction() as tx:
        art = register_artifact_version(
            tx,
            ArtifactVersion(
                "in-v1",
                1,
                1,
                "a" * 64,
                "phys-in-1",
                parent.owner_id,
                SOURCE_UPLOAD,
                "expr.tsv",
                conversation_id="conv-1",
                contaminated=True,
            ),
        )
        pins = bind(
            tx,
            parent,
            (Ref(art.artifact_id, 1, 1, art.content_digest, "expr.tsv"),),
        )
        assert not pins.allowed or pins.pin_group_id is not None
        r_c = qualify(
            c_ok,
            _signed_proof(c_ok, parent, VALID_TABLE, phys_ok),
            parent,
            context=QualificationContext(tx=tx),
        )
        assert "contaminated_input_dependency" in r_c.reason_codes


def test_format_secrets_d08_d38_and_contaminated_input(
    tmp_path: Path,
) -> None:
    """Structure, redaction, D08 index degradation, D38 repro, and pins."""
    _, clock, ledger = make_ledger(tmp_path / "checks")
    parent = _make_parent(ledger, now=clock.now_epoch())
    out_root = tmp_path / "w" / "out"
    for name, body, expected_code in (
        (
            "sec.tsv",
            b"gene\tval\nOs01\tsk-TESTCANARYSECRET9999999999\n",
            "secret_marker_detected",
        ),
        (
            "bad.tsv",
            b"gene\tscore\nOs01\t1\textra_col\n",
            "invalid_structure",
        ),
    ):
        phys, _, _ = _write_file(out_root / name, body)
        cand = _cand(out_root, name, parent=parent)
        res = qualify(cand, _signed_proof(cand, parent, body, phys), parent)
        assert expected_code in res.reason_codes
        assert "TESTCANARYSECRET" not in " ".join(res.reason_codes)
    _check_d08_d38(out_root, parent)
    _check_contaminated_pin(ledger, out_root, parent)


def _check_sdk_verified_reads() -> None:
    payloads = [SWAPPED_TABLE] * 4
    calls = 0

    def _fake_get_object(bucket: str, key: str) -> Any:
        nonlocal calls
        assert bucket == "phytomni" and key == "out/table.tsv"
        data = payloads[calls]
        calls += 1
        return SimpleNamespace(
            body=SimpleNamespace(buffer=data),
            header=[("etag", "same-etag"), ("versionId", "v1")],
        )

    client = SimpleNamespace(getObject=_fake_get_object)
    sdk_snap = read_verified_sdk_object(client, "phytomni", "out/table.tsv")
    assert sdk_snap.sha256 == _sha(SWAPPED_TABLE)
    assert sdk_snap.untrusted_etag == "same-etag"
    with pytest.raises(VerifiedReadError) as sdk_err:
        read_verified_sdk_object(
            client,
            "phytomni",
            "out/table.tsv",
            expected_sha256=_sha(VALID_TABLE),
        )
    assert sdk_err.value.code == "digest_mismatch"


def test_obs_storage_verified_helpers_and_terminal_bridge(
    tmp_path: Path,
) -> None:
    """Verified OBS helpers hash real bytes; terminal bridge stays opt-in."""
    root = tmp_path / "bucket"
    src = root / "out" / "table.tsv"
    src.parent.mkdir(parents=True)
    src.write_bytes(VALID_TABLE)
    snap = read_verified_object_snapshot(
        src, authorized_root=root / "out", untrusted_etag="fake-etag"
    )
    assert snap.size_bytes == len(VALID_TABLE) and snap.sha256 == _sha(
        VALID_TABLE
    )
    assert snap.stable_read is True
    frozen = freeze_verified_file(
        src, tmp_path / "frozen", authorized_root=root / "out"
    )
    assert frozen.frozen_sha256 == _sha(VALID_TABLE)
    with pytest.raises(VerifiedReadError) as mismatch:
        freeze_verified_file(
            src,
            tmp_path / "frozen",
            authorized_root=root / "out",
            expected_sha256=_sha(SWAPPED_TABLE),
        )
    assert mismatch.value.code == "digest_mismatch"
    _check_sdk_verified_reads()
    _, clock, ledger = make_ledger(tmp_path / "bridge")
    parent = _make_parent(ledger, now=clock.now_epoch())
    phys, _, _ = _write_file(src, VALID_TABLE)
    c1 = _cand(root / "out", "table.tsv", parent=parent)
    c2 = _cand(root / "out", "missing_proof.tsv", parent=parent)
    qset = qualify_terminal_artifact_set(
        (c1, c2),
        {c1.relative_path: _signed_proof(c1, parent, VALID_TABLE, phys)},
        parent,
    )
    assert len(qset.qualified) == 1 and len(qset.pending) == 1
    assert not qset.unqualified
    assert qualification.QUALIFICATION_SCHEMA_VERSION == 1
