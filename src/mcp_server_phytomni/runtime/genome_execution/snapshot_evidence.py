# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Fail-closed verification of same-instance snapshot restore and D08.

Verifies identity binding (D01, D04), same-round file consistency (R3),
observed native restore entrypoints and continuation inside H (A03), and
separates latest-index corruption warnings from isolation incidents (D08).
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import PurePosixPath
from typing import Any, Final, NamedTuple

from ...contracts.canonical_json import canonical_sha256
from ._policy import (
    WorkspacePolicyError,
    has_control_or_backslash,
    is_strict_int,
    is_within,
    norm_abs_path,
)
from .platform import (
    Proof,
    TrustedAuthority,
    get_default_authority,
    verify_prebind_proof,
)
from .supervision import start_key_digest
from .workspace import View

__all__ = [
    "SNAPSHOT_EVIDENCE_SCHEMA_VERSION",
    "DeliveryEvidence",
    "FileVersion",
    "IndexStatus",
    "NativeProbe",
    "Restore",
    "RestoreContext",
    "Round",
    "SnapshotDeliveryAssessment",
    "SnapshotEvidenceError",
    "assess_snapshot_delivery",
    "verify_restore",
]

SNAPSHOT_EVIDENCE_SCHEMA_VERSION: Final[int] = 1
_SHA256_RE: Final[re.Pattern[str]] = re.compile(r"^sha256:[a-f0-9]{64}$")
_INSTANCE_ID_RE: Final[re.Pattern[str]] = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$"
)
_VALID_DOMAINS: Final[frozenset[str]] = frozenset({"I", "W"})
_INDEX_ONLY_REASONS: Final[frozenset[str]] = frozenset(
    {
        "index_corrupt",
        "index_missing",
        "index_stale",
        "index_digest_mismatch",
        "index_path_mismatch",
    }
)


class SnapshotEvidenceError(ValueError):
    """Fail-closed parsing error for neutral snapshot evidence payloads."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


def _exact_map(
    raw: object, expected: frozenset[str], label: str
) -> Mapping[str, Any]:
    if (
        not isinstance(raw, Mapping)
        or not all(isinstance(key, str) for key in raw)
        or set(raw.keys()) != expected
    ):
        raise SnapshotEvidenceError("invalid_schema", label)
    return raw


def _req_str(data: Mapping[str, Any], key: str, label: str) -> str:
    val = data[key]
    if not isinstance(val, str):
        raise SnapshotEvidenceError("invalid_type", f"{label}.{key}")
    return val


def _req_bool(data: Mapping[str, Any], key: str, label: str) -> bool:
    val = data[key]
    if not isinstance(val, bool):
        raise SnapshotEvidenceError("invalid_type", f"{label}.{key}")
    return val


def _opt_str(data: Mapping[str, Any], key: str, label: str) -> str | None:
    val = data[key]
    if val is not None and not isinstance(val, str):
        raise SnapshotEvidenceError("invalid_type", f"{label}.{key}")
    return val


def _req_int(data: Mapping[str, Any], key: str, label: str) -> int:
    val = data[key]
    if not is_strict_int(val):
        raise SnapshotEvidenceError("invalid_type", f"{label}.{key}")
    return int(val)


def _int_seq(data: Mapping[str, Any], key: str, label: str) -> tuple[int, ...]:
    val = data[key]
    if not isinstance(val, list) or not all(is_strict_int(x) for x in val):
        raise SnapshotEvidenceError("invalid_type", f"{label}.{key}")
    return tuple(int(x) for x in val)


def _safe_norm(value: str | None) -> PurePosixPath | None:
    if (
        not isinstance(value, str)
        or not value
        or has_control_or_backslash(value)
    ):
        return None
    try:
        return norm_abs_path(value, "path")
    except WorkspacePolicyError:
        return None


class FileVersion(NamedTuple):
    """Digest-bound file entry verified for R3 same-round consistency."""

    path: str
    sha256: str
    size_bytes: int
    domain: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize this record to neutral JSON values."""
        return {
            "domain": self.domain,
            "path": self.path,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
        }

    @classmethod
    def from_dict(cls, raw: object) -> FileVersion:
        """Strictly parse a neutral JSON file-version mapping."""
        data = _exact_map(raw, frozenset(cls._fields), "file_version")
        norm = _safe_norm(_req_str(data, "path", "file_version"))
        if norm is None:
            raise SnapshotEvidenceError("invalid_path", "file_version.path")
        digest = _req_str(data, "sha256", "file_version")
        domain = _req_str(data, "domain", "file_version")
        size = _req_int(data, "size_bytes", "file_version")
        if (
            not _SHA256_RE.fullmatch(digest)
            or size < 0
            or domain not in _VALID_DOMAINS
        ):
            raise SnapshotEvidenceError(
                "invalid_file_version", norm.as_posix()
            )
        return cls(norm.as_posix(), digest, size, domain)


class Round(NamedTuple):
    """Restore-point evidence bound to one execution instance, W, and H."""

    round_number: int
    instance_id: str
    start_digest: str
    work_root: str
    history_root: str
    prefix: tuple[int, ...]
    prefix_hash: str
    round_file_path: str
    round_file_digest: str
    saver_history_root: str
    file_manifest: tuple[FileVersion, ...]
    read_only_inputs: tuple[FileVersion, ...]
    dependency_paths: tuple[str, ...] = ()
    dependency_paths_known: bool = True
    write_order_verified: bool = True
    round_write_complete: bool = True
    saved_at: int = 0
    snapshot_promised: bool = False

    @classmethod
    def from_dict(
        cls,
        raw: Mapping[str, Any],
        *,
        read_only_inputs: tuple[FileVersion, ...] = (),
        dependency_paths: tuple[str, ...] = (),
        dependency_paths_known: bool = True,
        snapshot_promised: bool = False,
    ) -> Round:
        """Parse neutral round JSON emitted by runtime snapshot helpers."""
        keys = frozenset(
            (
                set(cls._fields)
                - {
                    "prefix",
                    "read_only_inputs",
                    "dependency_paths",
                    "dependency_paths_known",
                    "snapshot_promised",
                }
            )
            | {"schema_version", "prefix_rounds"}
        )
        data = _exact_map(raw, keys, "round")
        if (
            _req_int(data, "schema_version", "round")
            != SNAPSHOT_EVIDENCE_SCHEMA_VERSION
        ):
            raise SnapshotEvidenceError("unsupported_schema", "round")
        manifest_raw = data["file_manifest"]
        if not isinstance(manifest_raw, list):
            raise SnapshotEvidenceError("invalid_type", "round.file_manifest")
        return cls(
            _req_int(data, "round_number", "round"),
            _req_str(data, "instance_id", "round"),
            _req_str(data, "start_digest", "round"),
            _req_str(data, "work_root", "round"),
            _req_str(data, "history_root", "round"),
            _int_seq(data, "prefix_rounds", "round"),
            _req_str(data, "prefix_hash", "round"),
            _req_str(data, "round_file_path", "round"),
            _req_str(data, "round_file_digest", "round"),
            _opt_str(data, "saver_history_root", "round") or "",
            tuple(FileVersion.from_dict(item) for item in manifest_raw),
            read_only_inputs,
            dependency_paths,
            dependency_paths_known,
            _req_bool(data, "write_order_verified", "round"),
            _req_bool(data, "round_write_complete", "round"),
            _req_int(data, "saved_at", "round"),
            snapshot_promised,
        )


class NativeProbe(NamedTuple):
    """Observed native restore load and post-restore continuation roots."""

    native_entry_supported: bool
    true_load_observed: bool
    loaded_round: int | None
    loaded_prefix: tuple[int, ...]
    context_history_root: str | None
    saver_history_root: str | None
    next_script_root: str | None
    next_round: int | None
    next_snapshot_root: str | None
    next_index_root: str | None

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> NativeProbe:
        """Decode neutral restore-probe JSON into a NativeProbe."""
        data = _exact_map(raw, frozenset(cls._fields), "native_probe")
        loaded, nxt = data["loaded_round"], data["next_round"]
        if (loaded is not None and not is_strict_int(loaded)) or (
            nxt is not None and not is_strict_int(nxt)
        ):
            raise SnapshotEvidenceError("invalid_type", "probe.round")
        return cls(
            _req_bool(data, "native_entry_supported", "probe"),
            _req_bool(data, "true_load_observed", "probe"),
            int(loaded) if loaded is not None else None,
            _int_seq(data, "loaded_prefix", "probe"),
            _opt_str(data, "context_history_root", "probe"),
            _opt_str(data, "saver_history_root", "probe"),
            _opt_str(data, "next_script_root", "probe"),
            int(nxt) if nxt is not None else None,
            _opt_str(data, "next_snapshot_root", "probe"),
            _opt_str(data, "next_index_root", "probe"),
        )


class IndexStatus(NamedTuple):
    """Observed latest snapshot index record status."""

    present: bool
    valid: bool
    latest_round: int | None
    round_file_path: str | None
    round_file_digest: str | None
    index_root: str | None
    index_path: str | None = None

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | None) -> IndexStatus:
        """Decode neutral index JSON emitted by runtime snapshot helpers."""
        if raw is None:
            return cls(False, False, None, None, None, None, None)
        keys = frozenset((set(cls._fields) - {"present"}) | {"updated_at"})
        data = _exact_map(raw, keys, "index")
        return cls(
            True,
            _req_bool(data, "valid", "index"),
            _req_int(data, "latest_round", "index"),
            _req_str(data, "round_file_path", "index"),
            _req_str(data, "round_file_digest", "index"),
            _req_str(data, "index_root", "index"),
            _req_str(data, "index_path", "index"),
        )


class DeliveryEvidence(NamedTuple):
    """Independent isolation and deliverable evidence used for D08."""

    isolation_verified: bool = True
    required_deliverables_intact: bool = False
    snapshot_promised: bool = False
    unexplained_writes: tuple[str, ...] = ()
    cross_domain_paths: tuple[str, ...] = ()


class RestoreContext(NamedTuple):
    """Live runtime observations required for fail-closed restore checks."""

    active_instance_id: str
    probe: NativeProbe | None = None
    current_private_files: tuple[FileVersion, ...] = ()
    current_inputs: tuple[FileVersion, ...] = ()
    restored_private_files: tuple[FileVersion, ...] = ()
    index_status: IndexStatus | None = None
    delivery: DeliveryEvidence | None = None
    observed_paths: tuple[str, ...] = ()
    authority: TrustedAuthority | None = None
    now: int | None = None
    guessed_max_filename: bool = False
    allow_unindexed_fallback: bool = False


class SnapshotDeliveryAssessment(NamedTuple):
    """Outcome of separating D08 index warnings from isolation incidents."""

    non_snapshot_delivery_allowed: bool
    escalate_isolation_incident: bool
    degradation_warning: str | None
    rejection_reasons: tuple[str, ...]


class Restore(NamedTuple):
    """Immutable restore verification result from :func:`verify_restore`."""

    allowed: bool
    loaded: int | None
    prefix: tuple[int, ...]
    next_round: int | None
    index_root: str | None
    rejection_reasons: tuple[str, ...]
    modified_files: bool
    grants_extra_retry: bool
    degradation_warning: str | None
    escalate_isolation_incident: bool
    non_snapshot_delivery_allowed: bool


class _CheckState:
    """Mutable internal accumulator for one :func:`verify_restore` call."""

    __slots__ = ("reasons", "cross_domain")

    def __init__(self) -> None:
        self.reasons: set[str] = set()
        self.cross_domain: bool = False

    def reject(self, code: str, *, escape: bool = False) -> None:
        """Record one rejection reason and optional cross-domain flag."""
        self.reasons.add(code)
        if escape:
            self.cross_domain = True
            self.reasons.add("cross_domain_path_escape")

    def sorted_reasons(self) -> tuple[str, ...]:
        """Return deduplicated rejection reasons in deterministic order."""
        return tuple(sorted(self.reasons))


def _compute_prefix_hash(point: Round) -> str:
    body = {
        "history_root": point.history_root,
        "instance_id": point.instance_id,
        "prefix_rounds": list(point.prefix),
        "round_number": point.round_number,
        "start_digest": point.start_digest,
    }
    return f"sha256:{canonical_sha256(body)}"


def _check_view_and_proof(
    view: View, proof: Proof, ctx: RestoreContext, state: _CheckState
) -> None:
    if not isinstance(view, View):
        state.reject("invalid_view")
        return
    if view.digest != f"sha256:{canonical_sha256(view.to_canonical_body())}":
        state.reject("view_digest_mismatch")
    if (
        view.history == view.work_root
        or is_within(view.history, view.output)
        or not is_within(view.history, view.work_root)
    ):
        state.reject("history_root_mismatch", escape=True)
    if (
        not isinstance(proof, Proof)
        or proof.ok is not True
        or proof.rejection_reasons
    ):
        state.reject("proof_not_ok")
        if isinstance(proof, Proof):
            for reason in proof.rejection_reasons:
                state.reject(reason)
        return
    pre = proof.prebind
    if pre is None:
        state.reject("proof_missing_prebind")
        return
    for failed, code in (
        (pre.start != view.start, "proof_start_mismatch"),
        (
            pre.start_key_digest != start_key_digest(view.start),
            "proof_start_digest_mismatch",
        ),
        (pre.binding_digest != view.binding_digest, "proof_binding_mismatch"),
        (
            proof.barrier is not None
            and proof.barrier.actual_generation != view.start.generation,
            "barrier_generation_mismatch",
        ),
    ):
        if failed:
            state.reject(code)
    authority = ctx.authority or get_default_authority()
    if not is_strict_int(ctx.now) or ctx.now is None:
        state.reject("missing_verification_timestamp")
    else:
        for code in verify_prebind_proof(
            pre, authority=authority, now=ctx.now
        ):
            state.reject(code)


def _check_root_match(
    raw: str | None,
    view: View,
    err_code: str,
    state: _CheckState,
    *,
    mode: str = "exact",
) -> None:
    norm = _safe_norm(raw)
    if norm is None or not is_within(norm, view.work_root):
        state.reject(err_code, escape=True)
        return
    h_root = view.history
    if mode == "exact":
        ok = norm == h_root
    elif mode == "strict_child":
        ok = norm != h_root and is_within(norm, h_root)
    else:
        ok = is_within(norm, h_root)
    if not ok:
        state.reject(err_code)


def _check_identity_and_roots(
    point: Round, view: View, ctx: RestoreContext, state: _CheckState
) -> None:
    if not ctx.active_instance_id or not _INSTANCE_ID_RE.fullmatch(
        ctx.active_instance_id
    ):
        state.reject("invalid_active_instance_id")
    elif point.instance_id != ctx.active_instance_id:
        state.reject("instance_replacement_forbidden")
    if point.start_digest != start_key_digest(view.start):
        state.reject("start_digest_mismatch")
    p_work = _safe_norm(point.work_root)
    if p_work is None or p_work != view.work_root:
        state.reject("work_root_mismatch", escape=p_work is None)
    _check_root_match(point.history_root, view, "history_root_mismatch", state)
    _check_root_match(
        point.saver_history_root, view, "saver_root_mismatch", state
    )
    _check_root_match(
        point.round_file_path,
        view,
        "round_path_outside_history",
        state,
        mode="strict_child",
    )
    for raw in ctx.observed_paths:
        obs = _safe_norm(raw)
        if obs is None or not is_within(obs, view.work_root):
            state.reject("observed_path_outside_workspace", escape=True)


def _check_round_metadata(
    point: Round, ctx: RestoreContext, state: _CheckState
) -> None:
    if ctx.guessed_max_filename:
        state.reject("max_filename_guess_forbidden")
    if not is_strict_int(point.round_number) or point.round_number < 1:
        state.reject("invalid_round_number")
    elif point.prefix != tuple(range(1, point.round_number + 1)):
        state.reject("prefix_non_contiguous")
    for failed, code in (
        (
            point.prefix_hash != _compute_prefix_hash(point),
            "prefix_hash_mismatch",
        ),
        (not point.round_write_complete, "round_write_incomplete"),
        (not point.write_order_verified, "write_order_unverified"),
        (
            not _SHA256_RE.fullmatch(point.round_file_digest),
            "invalid_round_digest",
        ),
    ):
        if failed:
            state.reject(code)


def _index_files(
    items: Sequence[FileVersion],
    expected_root: PurePosixPath,
    expected_domain: str | None,
    state: _CheckState,
    label: str,
) -> dict[str, FileVersion]:
    result: dict[str, FileVersion] = {}
    for entry in items:
        norm = _safe_norm(entry.path)
        if norm is None or entry.domain not in _VALID_DOMAINS:
            state.reject(f"invalid_{label}")
            continue
        if (
            expected_domain is not None and entry.domain != expected_domain
        ) or not is_within(norm, expected_root):
            state.reject(f"cross_domain_{label}", escape=True)
            continue
        if (
            not _SHA256_RE.fullmatch(entry.sha256)
            or not is_strict_int(entry.size_bytes)
            or entry.size_bytes < 0
        ):
            state.reject(f"invalid_{label}")
            continue
        key = norm.as_posix()
        if key in result:
            state.reject(f"duplicate_{label}")
        else:
            result[key] = entry._replace(path=key)
    return result


def _collect_expected_files(
    point: Round, view: View, state: _CheckState
) -> tuple[dict[str, FileVersion], dict[str, FileVersion]]:
    exp_priv: dict[str, FileVersion] = {}
    exp_ro: dict[str, FileVersion] = {}
    for entry in point.file_manifest:
        root = view.work_root if entry.domain == "W" else view.input_root
        indexed = _index_files((entry,), root, entry.domain, state, "manifest")
        for key, clean in indexed.items():
            target = exp_priv if clean.domain == "W" else exp_ro
            if key in target:
                state.reject("duplicate_manifest")
            else:
                target[key] = clean
    for key, clean in _index_files(
        point.read_only_inputs, view.input_root, "I", state, "input"
    ).items():
        if key in exp_ro and exp_ro[key] != clean:
            state.reject("read_only_input_digest_mismatch")
        exp_ro[key] = clean
    return exp_priv, exp_ro


def _verify_private_deps(
    point: Round,
    exp_priv: dict[str, FileVersion],
    exp_ro: dict[str, FileVersion],
    eff_priv: dict[str, FileVersion],
    state: _CheckState,
) -> None:
    if point.dependency_paths_known and point.dependency_paths:
        for raw_dep in point.dependency_paths:
            dep = _safe_norm(raw_dep)
            if dep is None:
                state.reject("invalid_dependency_path")
            elif dep.as_posix() not in exp_ro:
                key = dep.as_posix()
                if key not in exp_priv:
                    state.reject("dependency_snapshot_missing")
                elif eff_priv.get(key) != exp_priv[key]:
                    state.reject("private_file_round_mismatch")
        return
    if set(exp_priv.keys()) != set(eff_priv.keys()):
        state.reject("private_file_set_mismatch")
    if any(k in eff_priv and eff_priv[k] != v for k, v in exp_priv.items()):
        state.reject("private_file_round_mismatch")


def _check_file_consistency(
    point: Round, view: View, ctx: RestoreContext, state: _CheckState
) -> None:
    exp_priv, exp_ro = _collect_expected_files(point, view, state)
    cur_ro = _index_files(
        ctx.current_inputs, view.input_root, "I", state, "input"
    )
    for rel in view.input_paths:
        decl = _safe_norm(f"{view.input_root.as_posix()}/{rel}")
        if decl is None or not is_within(decl, view.input_root):
            state.reject("read_only_input_missing", escape=True)
        elif decl.as_posix() not in exp_ro:
            state.reject("read_only_input_missing")
    if set(cur_ro.keys()) != set(exp_ro.keys()) or any(
        cur_ro[k] != v for k, v in exp_ro.items()
    ):
        state.reject("read_only_input_digest_mismatch")
    cur_priv = _index_files(
        ctx.current_private_files, view.work_root, "W", state, "private_file"
    )
    restored = _index_files(
        ctx.restored_private_files, view.work_root, "W", state, "private_file"
    )
    _verify_private_deps(
        point, exp_priv, exp_ro, {**cur_priv, **restored}, state
    )


def _check_native_probe(
    point: Round, view: View, ctx: RestoreContext, state: _CheckState
) -> None:
    probe = ctx.probe
    if probe is None:
        state.reject("missing_native_probe")
        return
    for failed, code in (
        (not probe.native_entry_supported, "native_restore_entry_missing"),
        (not probe.true_load_observed, "simulated_or_unverified_load"),
        (probe.loaded_round != point.round_number, "loaded_round_mismatch"),
        (probe.loaded_prefix != point.prefix, "loaded_prefix_mismatch"),
        (probe.next_round != point.round_number + 1, "next_round_mismatch"),
    ):
        if failed:
            state.reject(code)
    _check_root_match(
        probe.context_history_root,
        view,
        "context_history_root_mismatch",
        state,
    )
    _check_root_match(
        probe.saver_history_root, view, "saver_history_root_mismatch", state
    )
    _check_root_match(
        probe.next_script_root,
        view,
        "next_script_outside_history",
        state,
        mode="within",
    )
    _check_root_match(
        probe.next_snapshot_root,
        view,
        "next_snapshot_outside_history",
        state,
        mode="within",
    )
    _check_root_match(
        probe.next_index_root, view, "next_index_root_mismatch", state
    )


def _check_index_status(
    point: Round, view: View, ctx: RestoreContext, state: _CheckState
) -> None:
    idx = ctx.index_status
    if idx is None:
        if not ctx.allow_unindexed_fallback:
            state.reject("index_missing")
        return
    if not idx.present:
        state.reject("index_missing")
        return
    if not idx.valid:
        state.reject("index_corrupt")
    if idx.valid or idx.index_root is not None:
        _check_root_match(idx.index_root, view, "index_root_mismatch", state)
    if idx.index_path:
        _check_root_match(
            idx.index_path,
            view,
            "index_path_outside_history",
            state,
            mode="strict_child",
        )
    for failed, code in (
        (idx.latest_round != point.round_number, "index_stale"),
        (idx.round_file_path != point.round_file_path, "index_path_mismatch"),
        (
            idx.round_file_digest != point.round_file_digest,
            "index_digest_mismatch",
        ),
    ):
        if failed:
            state.reject(code)


def assess_snapshot_delivery(
    restore_reasons: Sequence[str],
    delivery: DeliveryEvidence,
    *,
    cross_domain_detected: bool = False,
) -> SnapshotDeliveryAssessment:
    """Apply D08 separating latest-index corruption from isolation events."""
    reasons = tuple(sorted(set(restore_reasons)))
    if (
        cross_domain_detected
        or delivery.cross_domain_paths
        or delivery.unexplained_writes
        or not delivery.isolation_verified
    ):
        merged = tuple(sorted(set(reasons) | {"isolation_incident_escalated"}))
        return SnapshotDeliveryAssessment(False, True, None, merged)
    if not reasons:
        return SnapshotDeliveryAssessment(
            bool(delivery.required_deliverables_intact), False, None, ()
        )
    if delivery.snapshot_promised:
        return SnapshotDeliveryAssessment(
            False,
            False,
            "promised_snapshot_unavailable: restore verification failed",
            reasons,
        )
    if (
        set(reasons).issubset(_INDEX_ONLY_REASONS)
        and delivery.required_deliverables_intact
    ):
        return SnapshotDeliveryAssessment(
            True,
            False,
            "latest_snapshot_index_corrupt: non-snapshot delivery allowed",
            reasons,
        )
    return SnapshotDeliveryAssessment(False, False, None, reasons)


def verify_restore(
    point: Round,
    view: View,
    proof: Proof,
    *,
    context: RestoreContext | None = None,
) -> Restore:
    """Verify same-instance restore eligibility without mutating workspace."""
    if context is None:
        return Restore(
            False,
            None,
            (),
            None,
            None,
            ("missing_restore_evidence",),
            False,
            False,
            None,
            False,
            False,
        )
    state = _CheckState()
    _check_view_and_proof(view, proof, context, state)
    if isinstance(view, View):
        _check_identity_and_roots(point, view, context, state)
        _check_round_metadata(point, context, state)
        _check_file_consistency(point, view, context, state)
        _check_native_probe(point, view, context, state)
        _check_index_status(point, view, context, state)
    base_deliv = context.delivery or DeliveryEvidence(
        snapshot_promised=point.snapshot_promised
    )
    delivery = base_deliv._replace(
        snapshot_promised=base_deliv.snapshot_promised
        or point.snapshot_promised
    )
    eval_res = assess_snapshot_delivery(
        state.sorted_reasons(),
        delivery,
        cross_domain_detected=state.cross_domain,
    )
    if not state.reasons and not eval_res.escalate_isolation_incident:
        return Restore(
            True,
            point.round_number,
            point.prefix,
            context.probe.next_round if context.probe is not None else None,
            view.history.as_posix(),
            (),
            False,
            False,
            None,
            False,
            eval_res.non_snapshot_delivery_allowed,
        )
    return Restore(
        False,
        None,
        (),
        None,
        None,
        state.sorted_reasons(),
        False,
        False,
        eval_res.degradation_warning,
        eval_res.escalate_isolation_incident,
        eval_res.non_snapshot_delivery_allowed,
    )
