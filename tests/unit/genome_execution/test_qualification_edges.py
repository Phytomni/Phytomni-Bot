# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Edge-case tests for candidate nomination, qualification, and freezing."""

from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from execution_runtime import candidates as rt_candidates
from tests.unit.genome_execution.test_containment import (
    incident_event,
    make_ledger,
    make_proof,
)
from tests.unit.genome_execution.test_qualification import (
    BASE_NOW,
    SWAPPED_TABLE,
    VALID_REPORT,
    VALID_TABLE,
    _cand,
    _make_parent,
    _signed_proof,
    _start_key,
    _write_file,
)

from mcp_server_phytomni.runtime.genome_execution import (
    TrustedAuthority,
    get_default_authority,
)
from mcp_server_phytomni.runtime.genome_execution import (
    qualification as qual_mod,
)
from mcp_server_phytomni.runtime.genome_execution.incidents import (
    BlastRadiusGraph,
    ContainmentOptions,
    contain,
    ensure_incidents_schema,
)
from mcp_server_phytomni.runtime.genome_execution.qualification import (
    CutoffEvidence,
    QualificationContext,
    QualificationError,
    candidate_from_nomination,
    freeze_checked,
    qualify,
    sign_qualification_proof,
    stage_checked,
    verify_qualification_proof_signature,
)
from mcp_server_phytomni.runtime.genome_execution.references import (
    SOURCE_UPLOAD,
    ArtifactVersion,
    Ref,
    bind,
    register_artifact_version,
)
from mcp_server_phytomni.runtime.terminal_artifacts import (
    TerminalArtifactSet,
    qualify_terminal_artifact_set,
)
from mcp_server_phytomni.storage.obs_storage import (
    VerifiedReadError,
    freeze_verified_file,
    read_verified_object_snapshot,
    read_verified_sdk_object,
)

pytestmark = pytest.mark.unit


def _sha(data: bytes) -> str:
    return f"sha256:{hashlib.sha256(data).hexdigest()}"


def test_candidates_manifest_file_and_edge_rejections(tmp_path: Path) -> None:
    """Exercise real .phytomni-artifacts.json parsing and invalid inputs."""
    out_root = tmp_path / "w" / "out"
    hist_root = tmp_path / "w" / "out_20261224T000000Z"
    hist_root.mkdir(parents=True)
    _write_file(out_root / "table.tsv", VALID_TABLE)
    _write_file(out_root / "unlisted.tsv", VALID_TABLE)
    manifest_payload = {
        "version": "1.0",
        "artifacts": [
            {
                "path": "table.tsv",
                "role": "scientific_table",
                "deliverable_item": "table",
                "media_type": "text/tab-separated-values",
                "dependencies": ["in-v1"],
            }
        ],
    }
    _write_file(
        out_root / ".phytomni-artifacts.json",
        json.dumps(manifest_payload).encode("utf-8"),
    )
    sk = _start_key().to_dict()
    batch = rt_candidates.nominate_candidates(
        out_root, start_meta=sk, history_root=hist_root
    )
    assert batch.manifest_present and batch.manifest_valid
    assert len(batch.nominated) == 2
    parsed = rt_candidates.parse_nomination_batch_bytes(batch.to_json_bytes())
    assert parsed.digest == batch.digest

    # Malformed manifest still allows unmanifested nomination cleanly.
    _write_file(out_root / ".phytomni-artifacts.json", b"{bad json")
    bad_batch = rt_candidates.nominate_candidates(out_root, start_meta=sk)
    assert bad_batch.manifest_present and not bad_batch.manifest_valid
    assert len(bad_batch.nominated) == 2

    # Duplicate manifest entry marks manifest invalid.
    dup = rt_candidates.ManifestEntry("table.tsv", "scientific_table")
    dup_batch = rt_candidates.nominate_candidates(
        out_root, start_meta=sk, manifest_entries=(dup, dup)
    )
    assert dup_batch.manifest_present and not dup_batch.manifest_valid

    # Invalid start_meta, relative output_root, and output inside history.
    with pytest.raises(rt_candidates.CandidateError):
        rt_candidates.nominate_candidates(out_root, start_meta={"bad": 1})
    with pytest.raises(rt_candidates.CandidateError):
        rt_candidates.nominate_candidates("relative/out", start_meta=sk)
    with pytest.raises(rt_candidates.CandidateError):
        rt_candidates.nominate_candidates(
            hist_root / "nested", start_meta=sk, history_root=hist_root
        )
    assert (
        rt_candidates.classify_exclusion_reason("../escape.tsv")
        == "invalid_path_excluded"
    )
    assert (
        rt_candidates.classify_exclusion_reason(
            "round_0001.json", history_root=hist_root.as_posix()
        )
        == "history_excluded"
    )

    # Tampered digest and forged nominated_only rejected on parse.
    tampered = batch.to_dict()
    tampered["digest"] = "sha256:" + "0" * 64
    with pytest.raises(rt_candidates.CandidateError) as err:
        rt_candidates.parse_nomination_batch_dict(tampered)
    assert err.value.code == "digest_mismatch"

    forged_item = batch.to_dict()
    forged_item["nominated"][0]["nominated_only"] = False
    with pytest.raises(rt_candidates.CandidateError) as err2:
        rt_candidates.parse_nomination_batch_dict(forged_item)
    assert err2.value.code == "self_certification_forbidden"

    with pytest.raises(QualificationError):
        candidate_from_nomination(
            {**batch.nominated[0].to_dict(), "allowed": True},
            authorized_root=out_root.as_posix(),
            parent_id="p-1",
        )


def _check_cutoff_variants(cand: Any, parent: Any, phys: str) -> None:
    unproven_cut = CutoffEvidence(
        cutoff_active=True,
        stopped_at=BASE_NOW + 200,
        distinct_blocked_count=3,
        all_violations_proven_blocked=False,
        blocked_before_write_or_leak=False,
        violation_classification="blocked_proven",
    )
    res_unp = qualify(
        cand,
        _signed_proof(
            cand, parent, VALID_TABLE, phys, cutoff_evidence=unproven_cut
        ),
        parent,
    )
    assert "unproven_blocked_violations" in res_unp.reason_codes
    proven_cut = unproven_cut._replace(
        all_violations_proven_blocked=True, blocked_before_write_or_leak=True
    )
    res_rel = qualify(
        cand,
        _signed_proof(
            cand,
            parent,
            VALID_TABLE,
            phys,
            finalized_at=BASE_NOW + 100,
            cutoff_evidence=proven_cut,
            related_to_violation=True,
        ),
        parent,
    )
    assert "violation_or_contamination_related" in res_rel.reason_codes
    res_notime = qualify(
        cand,
        _signed_proof(
            cand,
            parent,
            VALID_TABLE,
            phys,
            finalized_at=None,
            cutoff_evidence=proven_cut,
        ),
        parent,
    )
    assert res_notime.disposition == "pending_evidence"
    for cut_ev, code in (
        (CutoffEvidence(artifact_frozen=True), "artifact_frozen_by_hold"),
        (
            CutoffEvidence(violation_classification="suspected_breach"),
            "containment_breach_active",
        ),
    ):
        res = qualify(
            cand,
            _signed_proof(
                cand, parent, VALID_TABLE, phys, cutoff_evidence=cut_ev
            ),
            parent,
        )
        assert not res.allowed and code in res.reason_codes


def test_cutoff_breach_deadline_and_authority_edges(tmp_path: Path) -> None:
    """Reject unproven cutoffs, breaches, deadlines, and bad proofs."""
    _, clock, ledger = make_ledger(tmp_path / "cutoff_edges")
    parent = _make_parent(ledger, now=clock.now_epoch())
    out_root = tmp_path / "w" / "out"
    phys, _, _ = _write_file(out_root / "table.tsv", VALID_TABLE)
    cand = _cand(out_root, "table.tsv", parent=parent)
    _check_cutoff_variants(cand, parent, phys)

    res_late = qualify(
        cand,
        _signed_proof(
            cand, parent, VALID_TABLE, phys, finalized_at=parent.deadline + 1
        ),
        parent,
    )
    assert not res_late.allowed and not res_late.eligible_before_deadline
    assert "finalized_after_deadline" in res_late.reason_codes
    bad_ver = _signed_proof(
        cand, parent, VALID_TABLE, phys, content_version="latest"
    )
    assert (
        "invalid_content_version"
        in qualify(cand, bad_ver, parent).reason_codes
    )
    bad_auth = _signed_proof(
        cand, parent, VALID_TABLE, phys, authority_kind="task_code"
    )
    assert (
        "untrusted_proof_authority"
        in qualify(cand, bad_auth, parent).reason_codes
    )
    signed = _signed_proof(cand, parent, VALID_TABLE, phys)
    assert verify_qualification_proof_signature(
        signed, get_default_authority()
    )
    tampered = signed._replace(content_version="cv-9.9.9")
    assert not verify_qualification_proof_signature(
        tampered, get_default_authority()
    )
    assert (
        "proof_attestation_invalid"
        in qualify(cand, tampered, parent).reason_codes
    )
    with pytest.raises(QualificationError):
        sign_qualification_proof(
            signed, TrustedAuthority("x", "task_code", b"k")
        )


def test_live_tier2_hold_and_pin_block(tmp_path: Path) -> None:
    """Live suspected breach and held pin groups reject even pre-cutoff."""
    _, clock, ledger = make_ledger(tmp_path / "live_hold")
    parent = _make_parent(ledger, now=clock.now_epoch())
    out_root = tmp_path / "w" / "out"
    phys, _, _ = _write_file(out_root / "table.tsv", VALID_TABLE)
    cand = _cand(out_root, "table.tsv", parent=parent, child_id="child-h")
    proof = _signed_proof(
        cand, parent, VALID_TABLE, phys, finalized_at=clock.now_epoch() + 5
    )
    with ledger.transaction() as tx:
        art = register_artifact_version(
            tx,
            ArtifactVersion(
                artifact_id="in-ok",
                logical_version=1,
                file_version=1,
                content_digest="b" * 64,
                physical_object_id="phys-ok",
                owner_id=parent.owner_id,
                source_kind=SOURCE_UPLOAD,
                display_name="in.tsv",
                conversation_id="conv-1",
            ),
        )
        pins = bind(
            tx,
            parent,
            (Ref(art.artifact_id, 1, 1, art.content_digest, "in.tsv"),),
        )
        assert pins.allowed and pins.pin_group_id is not None
        contain(
            tx,
            incident_event(
                "ev-sus-1",
                "suspected_breach",
                child_id="child-h",
                recorded_at=clock.now_epoch() + 10,
                extra={"parent_id": parent.id, "scope_known": False},
            ),
            make_proof(
                run_id=parent.run_id,
                child_id="child-h",
                owner_id=parent.owner_id,
                now=clock.now_epoch(),
            ),
        )
        res = qualify(
            cand,
            proof,
            parent,
            context=QualificationContext(
                tx=tx, pin_group_id=pins.pin_group_id
            ),
        )
        assert not res.allowed
        assert "artifact_frozen_by_hold" in res.reason_codes
        assert "containment_breach_active" in res.reason_codes
        assert "input_pin_blocked" in res.reason_codes


def _assert_format_matrix(out_root: Path, parent: Any) -> None:
    p_csv, _, _ = _write_file(out_root / "ok.csv", b"g,v\nOs1,1\n")
    c_csv = _cand(
        out_root,
        "ok.csv",
        parent=parent,
        purpose="scientific_table",
        item="data",
        media_type="text/csv",
    )
    grd = (
        qualify(
            c_csv,
            _signed_proof(
                c_csv,
                parent,
                b"g,v\nOs1,1\n",
                p_csv,
                purpose="scientific_table",
                item="data",
            ),
            parent,
        ),
    )
    for name, body, role, mtype, expect_ok in _format_samples():
        phys, _, _ = _write_file(out_root / name, body)
        item = "report" if role == "scientific_report" else "data"
        cand = _cand(
            out_root,
            name,
            parent=parent,
            purpose=role,
            item=item,
            media_type=mtype,
            grounding_refs=("ok.csv",) if item == "report" else (),
        )
        if name == "ok.fasta":
            cand = cand._replace(expected_format="fasta")
        ctx = QualificationContext(
            qualified_grounding=grd if item == "report" else ()
        )
        proof = _signed_proof(
            cand, parent, body, phys, purpose=role, item=item
        )
        assert (
            qualify(cand, proof, parent, context=ctx).allowed is expect_ok
        ), name


def _format_samples() -> tuple[tuple[str, bytes, str, str, bool], ...]:
    png = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
        + b"\x00" * 17
        + b"IEND\xaeB`\x82"
    )
    svg = b'<svg xmlns="http://www.w3.org/2000/svg"><circle r="1"/></svg>'
    return (
        (
            "ok.json",
            b'{"a":1,"b":[2,3]}',
            "scientific_data",
            "application/json",
            True,
        ),
        (
            "dup.json",
            b'{"a":1,"a":2}',
            "scientific_data",
            "application/json",
            False,
        ),
        (
            "nan.json",
            b'{"a":NaN}',
            "scientific_data",
            "application/json",
            False,
        ),
        ("ok.csv", b"g,v\nOs1,1\n", "scientific_table", "text/csv", True),
        (
            "empty.tsv",
            b"",
            "scientific_table",
            "text/tab-separated-values",
            False,
        ),
        ("ok.svg", svg, "scientific_figure", "image/svg+xml", True),
        (
            "xxe.svg",
            b'<!DOCTYPE svg [<!ENTITY x "y">]><svg/>',
            "scientific_figure",
            "image/svg+xml",
            False,
        ),
        ("ok.png", png, "scientific_figure", "image/png", True),
        (
            "ok.pdf",
            b"%PDF-1.4\nbody\n%%EOF\n",
            "scientific_report",
            "application/pdf",
            True,
        ),
        (
            "ok.jpg",
            b"\xff\xd8\xff\xe0abc\xff\xd9",
            "scientific_figure",
            "image/jpeg",
            True,
        ),
        (
            "ok.fasta",
            b">seq1\nATGCGT\n",
            "scientific_data",
            "text/plain",
            True,
        ),
        ("ok.py", b"VALUE = 1 + 2\n", "repro_code", "text/x-python", True),
        ("bad.py", b"def broken(:\n", "repro_code", "text/x-python", False),
    )


def _check_freeze_and_bridge(
    out_root: Path, parent: Any, dirs: tuple[Path, Path]
) -> None:
    freeze_dir, stage_dir = dirs
    phys_t, _, _ = _write_file(out_root / "t.tsv", VALID_TABLE)
    c_ok = _cand(out_root, "t.tsv", parent=parent)
    p_ok = _signed_proof(c_ok, parent, VALID_TABLE, phys_t)
    with pytest.raises(QualificationError) as not_frz:
        stage_checked(
            qualify(c_ok, p_ok, parent),
            stage_dir=stage_dir,
            authorized_freeze_root=freeze_dir,
        )
    assert not_frz.value.code == "not_frozen"
    swapped = qualify(
        c_ok, _signed_proof(c_ok, parent, SWAPPED_TABLE, phys_t), parent
    )
    with pytest.raises(QualificationError):
        freeze_checked(swapped, c_ok, p_ok, freeze_dir=freeze_dir)
    ctx = QualificationContext(freeze_dir=freeze_dir, stage_dir=stage_dir)
    full = qualify(c_ok, p_ok, parent, context=ctx)
    assert (
        full.stage == "staged"
        and full.digest == full.frozen_digest == full.staged_digest
    )
    p_d08 = _signed_proof(
        c_ok, parent, VALID_TABLE, phys_t, snapshot_index_corrupt=True
    )
    qset = qualify_terminal_artifact_set(
        (c_ok,),
        {c_ok.relative_path: p_d08},
        parent,
        terminal_set=TerminalArtifactSet(artifacts=(), warnings=()),
    )
    assert any(
        w.code == "latest_snapshot_index_corrupt" for w in qset.warnings
    )


def test_formats_purpose_exclusions_and_freeze_guards(tmp_path: Path) -> None:
    """Cover JSON/CSV/PNG/SVG/PDF/JPEG/FASTA/Python, reports, and staging."""
    _, clock, ledger = make_ledger(tmp_path / "formats")
    parent = _make_parent(ledger, now=clock.now_epoch())
    out_root = tmp_path / "w" / "out"
    _assert_format_matrix(out_root, parent)
    assert not qualify(
        _cand(out_root, "../escape.tsv", parent=parent), None, parent
    ).allowed
    assert (
        "unauthorized_root"
        in qualify(
            _cand(Path("/tmp"), "x.tsv", parent=parent), None, parent
        ).reason_codes
    )
    phys_t, _, _ = _write_file(out_root / "t.tsv", VALID_TABLE)
    c_snap = _cand(out_root, "t.tsv", parent=parent, is_snapshot_artifact=True)
    p_snap = _signed_proof(
        c_snap, parent, VALID_TABLE, phys_t, snapshot_index_corrupt=True
    )
    assert (
        "promised_snapshot_unavailable"
        in qualify(c_snap, p_snap, parent).reason_codes
    )
    c_bad_p = _cand(out_root, "t.tsv", parent=parent, purpose="execution_log")
    p_bad_p = _signed_proof(
        c_bad_p, parent, VALID_TABLE, phys_t, purpose="execution_log"
    )
    assert "invalid_purpose" in qualify(c_bad_p, p_bad_p, parent).reason_codes
    _check_freeze_and_bridge(
        out_root, parent, (tmp_path / "freeze", tmp_path / "stage")
    )


def _check_sdk_unstable_and_noref(auth: Path, tmp_path: Path) -> None:
    seq = [VALID_TABLE, SWAPPED_TABLE]
    idx = 0

    def _mutating_get_object(bucket: str, key: str) -> SimpleNamespace:
        nonlocal idx
        assert bucket and key
        data = seq[idx]
        idx += 1
        return SimpleNamespace(
            body=SimpleNamespace(response=BytesIO(data)),
            header={"ETag": "same"},
        )

    with pytest.raises(VerifiedReadError) as unst:
        read_verified_sdk_object(
            SimpleNamespace(getObject=_mutating_get_object),
            "phytomni",
            "out/r.tsv",
        )
    assert unst.value.code == "unstable_read"
    _, clock, ledger = make_ledger(tmp_path / "noref")
    parent = _make_parent(ledger, now=clock.now_epoch())
    phys_r, _, _ = _write_file(auth / "rep.md", VALID_REPORT)
    c_rep = _cand(
        auth,
        "rep.md",
        parent=parent,
        purpose="scientific_report",
        item="report",
        media_type="text/markdown",
    )
    p_rep = _signed_proof(
        c_rep,
        parent,
        VALID_REPORT,
        phys_r,
        purpose="scientific_report",
        item="report",
    )
    assert "ungrounded_report" in qualify(c_rep, p_rep, parent).reason_codes


def test_obs_storage_unstable_read_and_symlink_ancestor_guards(
    tmp_path: Path,
) -> None:
    """Cover ancestor symlink escape, immutable conflict, and SDK streams."""
    auth, outside = tmp_path / "auth", tmp_path / "outside"
    outside.mkdir(parents=True)
    (outside / "f.tsv").write_bytes(VALID_TABLE)
    auth.mkdir()
    os.symlink(outside, auth / "sub")
    with pytest.raises(VerifiedReadError) as esc:
        read_verified_object_snapshot(
            auth / "sub" / "f.tsv", authorized_root=auth
        )
    assert esc.value.code == "symlink_escape"
    src = auth / "real.tsv"
    src.write_bytes(VALID_TABLE)
    freeze_dir = tmp_path / "frz"
    snap = freeze_verified_file(src, freeze_dir, authorized_root=auth)
    assert snap.frozen_path is not None
    frozen_p = Path(snap.frozen_path)
    os.chmod(frozen_p, 0o644)
    frozen_p.write_bytes(SWAPPED_TABLE)
    with pytest.raises(VerifiedReadError) as conflict:
        freeze_verified_file(src, freeze_dir, authorized_root=auth)
    assert conflict.value.code == "immutable_target_conflict"
    _check_sdk_unstable_and_noref(auth, tmp_path)


def _check_purpose_mismatches(c_t: Any, p_t: Any, parent: Any) -> None:
    cases = (
        (
            c_t._replace(nominated_from_manifest=False),
            p_t._replace(allow_unmanifested_recovery=False),
            "unmanifested_recovery_forbidden",
        ),
        (
            c_t._replace(nominated_from_manifest=False),
            p_t._replace(delivery_permitted=False),
            "delivery_not_permitted",
        ),
        (
            c_t,
            p_t._replace(delivery_permitted=False),
            "delivery_not_permitted",
        ),
        (
            c_t._replace(declared_purpose=None),
            p_t._replace(authorized_purpose=None),
            "missing_independent_purpose",
        ),
        (
            c_t._replace(declared_purpose="scientific_data"),
            p_t._replace(authorized_purpose="scientific_table"),
            "purpose_mismatch",
        ),
        (
            c_t._replace(declared_item="figure"),
            p_t._replace(deliverable_item="table"),
            "deliverable_item_mismatch",
        ),
    )
    for c_mod, p_mod, expected_code in cases:
        signed = sign_qualification_proof(p_mod, get_default_authority())
        res = qualify(c_mod, signed, parent)
        assert not res.allowed and expected_code in res.reason_codes


def _check_fallbacks_and_toctou(
    out_root: Path, c_t: Any, p_t: Any, parent: Any, mp: pytest.MonkeyPatch
) -> None:
    for rel, body, role in (
        ("blob.bin", b"\x01\x02\x03\x04", "scientific_data"),
        ("note.dat", b"plain text note\n", "scientific_text"),
        ("script.dat", b"X = 1\n", "repro_code"),
    ):
        phys_b, _, _ = _write_file(out_root / rel, body)
        c_b = _cand(
            out_root,
            rel,
            parent=parent,
            purpose=role,
            item="data",
            media_type="application/octet-stream",
        )
        p_b = _signed_proof(
            c_b, parent, body, phys_b, purpose=role, item="data"
        )
        assert qualify(c_b, p_b, parent).allowed, rel
    mp.setattr(qual_mod, "read_checked_bytes", lambda _path: SWAPPED_TABLE)
    assert "unstable_read" in qualify(c_t, p_t, parent).reason_codes


def _check_direct_exclusions(
    out_root: Path, hist_root: Path, parent: Any
) -> None:
    for rel, body, code in (
        ("drafts/a.tsv", VALID_TABLE, "draft_excluded"),
        ("logs/run.log", b"log", "raw_log_excluded"),
        ("config.yaml", b"k: v\n", "config_excluded"),
        ("out_20261224T000000Z/round_0001.json", b"{}", "history_excluded"),
        (".phytomni-artifacts.json", b"{}", "manifest_excluded"),
    ):
        phys, _, _ = _write_file(out_root / rel, body)
        c = _cand(out_root, rel, parent=parent, hist_root=hist_root)
        res = qualify(c, _signed_proof(c, parent, body, phys), parent)
        assert not res.allowed and code in res.reason_codes


def test_qualification_checks_exclusions_purpose_and_toctou_edges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Hit exclusion, purpose mismatch, expected root, and TOCTOU paths."""
    _, clock, ledger = make_ledger(tmp_path / "chk_edges")
    parent = _make_parent(ledger, now=clock.now_epoch())
    out_root = tmp_path / "w" / "out"
    hist_root = tmp_path / "w" / "out_20261224T000000Z"
    hist_root.mkdir(parents=True)
    _check_direct_exclusions(out_root, hist_root, parent)
    phys_t, _, _ = _write_file(out_root / "t.tsv", VALID_TABLE)
    c_t = _cand(out_root, "t.tsv", parent=parent, hist_root=hist_root)
    p_t = _signed_proof(c_t, parent, VALID_TABLE, phys_t)
    ctx_other = QualificationContext(
        expected_output_root=(tmp_path / "other").as_posix()
    )
    assert (
        "unauthorized_root"
        in qualify(c_t, p_t, parent, context=ctx_other).reason_codes
    )
    c_in_h = _cand(hist_root, "t.tsv", parent=parent, hist_root=hist_root)
    assert "history_excluded" in qualify(c_in_h, None, parent).reason_codes
    _check_purpose_mismatches(c_t, p_t, parent)
    _check_fallbacks_and_toctou(out_root, c_t, p_t, parent, monkeypatch)


def _check_prefixed_contaminated_pin(
    tmp_path: Path, out_root: Path, phys: str, bare_hex: str
) -> None:
    _, clock2, ledger2 = make_ledger(tmp_path / "digest_pin")
    parent2 = _make_parent(ledger2, now=clock2.now_epoch())
    c_pin = _cand(
        out_root,
        "dup.tsv",
        parent=parent2,
        input_pins=(f"sha256:{bare_hex}",),
        declared_dependencies=(),
    )
    p_pin = _signed_proof(
        c_pin, parent2, VALID_TABLE, phys, finalized_at=clock2.now_epoch() + 5
    )
    with ledger2.transaction() as tx:
        register_artifact_version(
            tx,
            ArtifactVersion(
                artifact_id="art-contam-dig",
                logical_version=1,
                file_version=1,
                content_digest=bare_hex,
                physical_object_id="phys-c-1",
                owner_id=parent2.owner_id,
                source_kind=SOURCE_UPLOAD,
                display_name="bad.tsv",
                conversation_id="conv-1",
                contaminated=True,
            ),
        )
        res_pin = qualify(
            c_pin, p_pin, parent2, context=QualificationContext(tx=tx)
        )
        assert not res_pin.allowed
        assert "contaminated_input_dependency" in res_pin.reason_codes


def test_bare_digest_hold_and_prefixed_contaminated_pin(
    tmp_path: Path,
) -> None:
    """Match bare Task 12 digest holds and Task 13 contaminated digests."""
    _, clock, ledger = make_ledger(tmp_path / "digest_norm")
    parent = _make_parent(ledger, now=clock.now_epoch())
    out_root = tmp_path / "w" / "out"
    phys, _, _ = _write_file(out_root / "dup.tsv", VALID_TABLE)
    bare_hex = hashlib.sha256(VALID_TABLE).hexdigest()
    cand = _cand(out_root, "dup.tsv", parent=parent, child_id="child-clean")
    proof = _signed_proof(
        cand, parent, VALID_TABLE, phys, finalized_at=clock.now_epoch() + 5
    )
    with ledger.transaction() as tx:
        contain(
            tx,
            incident_event(
                "ev-dig-hold",
                "suspected_breach",
                child_id="child-other",
                recorded_at=clock.now_epoch() + 10,
                extra={"parent_id": "parent-other"},
            ),
            make_proof(
                run_id="run-other",
                child_id="child-other",
                owner_id="owner-b",
                now=clock.now_epoch(),
            ),
            options=ContainmentOptions(
                blast_radius=BlastRadiusGraph(
                    scope_known=True,
                    children=frozenset({"child-other"}),
                    content_digests=frozenset({bare_hex}),
                )
            ),
        )
        res_hold = qualify(
            cand, proof, parent, context=QualificationContext(tx=tx)
        )
        assert not res_hold.allowed
        assert "artifact_frozen_by_hold" in res_hold.reason_codes
    _check_prefixed_contaminated_pin(tmp_path, out_root, phys, bare_hex)


def test_manifested_requires_independent_purpose_and_item(
    tmp_path: Path,
) -> None:
    """Manifested candidates fail when proof omits purpose or item."""
    _, clock, ledger = make_ledger(tmp_path / "indep_meta")
    parent = _make_parent(ledger, now=clock.now_epoch())
    out_root = tmp_path / "w" / "out"
    phys, _, _ = _write_file(out_root / "t.tsv", VALID_TABLE)
    cand = _cand(out_root, "t.tsv", parent=parent, from_manifest=True)
    no_purpose = _signed_proof(
        cand, parent, VALID_TABLE, phys, purpose=None, item="table"
    )
    r_np = qualify(cand, no_purpose, parent)
    assert not r_np.allowed
    assert "missing_independent_purpose" in r_np.reason_codes

    no_item = _signed_proof(
        cand, parent, VALID_TABLE, phys, purpose="scientific_table", item=None
    )
    r_ni = qualify(cand, no_item, parent)
    assert not r_ni.allowed
    assert "missing_independent_item" in r_ni.reason_codes


def _assert_foreign_pins(
    ledger: Any, p_a: Any, p_other: Any, args: tuple[Any, Any, int]
) -> None:
    cand, proof, now = args
    with ledger.transaction() as tx:
        art = register_artifact_version(
            tx,
            ArtifactVersion(
                f"art-{p_other.id}",
                1,
                1,
                "c" * 64,
                f"phys-{p_other.id}",
                p_other.owner_id,
                SOURCE_UPLOAD,
                "b.tsv",
                conversation_id="conv-b",
            ),
        )
        pins = bind(
            tx,
            p_other,
            (Ref(art.artifact_id, 1, 1, art.content_digest, "b.tsv"),),
        )
        assert pins.allowed and pins.pin_group_id is not None
        res = qualify(
            cand,
            proof,
            p_a,
            context=QualificationContext(
                tx=tx, pin_group_id=pins.pin_group_id
            ),
        )
        assert not res.allowed and "input_pin_blocked" in res.reason_codes
        if p_other.owner_id == p_a.owner_id:
            assert "pin_parent_mismatch" in res.reason_codes
        del now


def test_pin_group_scoping_and_stopped_child_fail_closed(
    tmp_path: Path,
) -> None:
    """Reject foreign pin groups and unexpected stopped child states."""
    _, clock, ledger = make_ledger(tmp_path / "pin_scope")
    now = clock.now_epoch()
    p_a = _make_parent(ledger, now=now, owner_id="owner-a")
    p_b = _make_parent(
        ledger,
        now=now,
        owner_id="owner-b",
        request_key="req-b",
        execution_id="exec-b",
    )
    p_a2 = _make_parent(
        ledger,
        now=now,
        owner_id="owner-a",
        request_key="req-a2",
        submission_id="sub-a2",
        execution_id="exec-a2",
        run_id="run-a2",
    )
    out_root = tmp_path / "w" / "out"
    phys, _, _ = _write_file(out_root / "t.tsv", VALID_TABLE)
    cand = _cand(out_root, "t.tsv", parent=p_a, child_id="child-s")
    proof = _signed_proof(cand, p_a, VALID_TABLE, phys, finalized_at=now + 5)
    _assert_foreign_pins(ledger, p_a, p_b, (cand, proof, now))
    _assert_foreign_pins(ledger, p_a, p_a2, (cand, proof, now))
    with ledger.transaction() as tx:
        ensure_incidents_schema(tx.conn)
        tx.conn.execute(
            "INSERT INTO ge_child_violation_state VALUES ("
            "?, ?, ?, 1, 1, 0, 0, ?, NULL, NULL, 'other', 0, 0, "
            "'unknown_stop', NULL, ?)",
            (p_a.owner_id, p_a.id, "child-s", now, now),
        )
        r_stop = qualify(cand, proof, p_a, context=QualificationContext(tx=tx))
        assert not r_stop.allowed
        assert "containment_breach_active" in r_stop.reason_codes


def test_freeze_concurrent_threads_and_src_swap_guard(tmp_path: Path) -> None:
    """Concurrent freezes avoid temp collisions and reject swapped FIFOs."""
    auth, freeze_dir = tmp_path / "auth", tmp_path / "freeze"
    auth.mkdir()
    src = auth / "t.tsv"
    src.write_bytes(VALID_TABLE)

    def _run_freeze(_idx: int) -> str:
        snap = freeze_verified_file(src, freeze_dir, authorized_root=auth)
        assert snap.frozen_path is not None
        return snap.frozen_path

    with ThreadPoolExecutor(max_workers=8) as pool:
        paths = list(pool.map(_run_freeze, range(16)))
    assert len(set(paths)) == 1 and not list(freeze_dir.glob("*.tmp"))
    assert os.lstat(paths[0]).st_nlink == 1
    fifo = auth / "pipe.tsv"
    os.mkfifo(fifo)
    with pytest.raises(VerifiedReadError) as fifo_err:
        freeze_verified_file(fifo, freeze_dir, authorized_root=auth)
    assert fifo_err.value.code == "not_regular_file"
