#!/usr/bin/env python3
# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Official C5 model x workflow matrix CLI publishing atomic 8-file packs.

Top-level imports stay stdlib-only so ``--help`` and fail-closed authorization
checks run cleanly in stripped environments without loading ``.env``.
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import contextlib
import errno
import hashlib
import importlib
import os
import re
import stat
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, NoReturn, TypedDict, Unpack

if TYPE_CHECKING:
    from mcp_server_phytomni.contracts.bot_run_config import Row
    from mcp_server_phytomni.experiments import RunContext

__all__ = [
    "DEFAULT_CUTOFF_TS",
    "DEFAULT_EXPORTED_TS",
    "MATRIX_PRODUCER_ID",
    "MatrixPackOptions",
    "build_matrix_profiles",
    "default_synthetic_matrix_executor",
    "execute_matrix_pack",
    "main",
]

REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[1]
MATRIX_PRODUCER_ID: Final[str] = "bot-c5-matrix"
DEFAULT_CUTOFF_TS: Final[str] = "2026-12-19T10:05:00.000Z"
DEFAULT_EXPORTED_TS: Final[str] = "2026-12-19T10:06:00.000Z"

_CONTRACT_MANIFEST_REL: Final[Path] = Path(
    "docs/contracts/bot-run-config/v1/MANIFEST.sha256"
)
_TESTING_ENV: Final[str] = "PHYTOMNI_TESTING"
_TRUST_ENV: Final[str] = "C5_TEST_TRUST"
_MAX_INPUT_BYTES: Final[int] = 16 * 1024 * 1024
_CLOCK_ORIGIN: Final[datetime] = datetime(2026, 12, 19, 10, 0, 0, tzinfo=UTC)
_NON_TOOL_CATS: Final[frozenset[str]] = frozenset({"model", "relay_gateway"})
_TS_RE: Final[re.Pattern[str]] = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$"
)
_MATRIX_OPT_KEYS: Final[frozenset[str]] = frozenset(
    {
        "allowed_profiles",
        "executor",
        "witness_dir",
        "registration_path",
        "expected_shas",
        "trust_registry",
        "now_ts",
        "cutoff_ts",
        "exported_ts",
        "producer_commit",
        "contract_manifest_sha256",
    }
)


class MatrixPackOptions(TypedDict, total=False):
    """Optional overrides accepted by ``execute_matrix_pack``."""

    allowed_profiles: Mapping[str, Row] | None
    executor: Any | None
    witness_dir: Path | None
    registration_path: Path | None
    expected_shas: Mapping[str, str] | None
    trust_registry: Sequence[Row] | None
    now_ts: str | None
    cutoff_ts: str
    exported_ts: str
    producer_commit: str | None
    contract_manifest_sha256: str | None


class _MatrixCliError(ValueError):
    """Sanitized CLI error carrying only a safe code and logical path."""

    def __init__(self, code: str, path: str) -> None:
        super().__init__(f"{code} at {path}")
        self.code = code
        self.path = path


def _abort(code: str, path: str) -> NoReturn:
    raise _MatrixCliError(code, path) from None


class _StrictParser(argparse.ArgumentParser):
    """Argument parser raising sanitized ``_MatrixCliError`` on bad flags."""

    def error(self, message: str) -> NoReturn:
        del message
        _abort("invalid_arguments", "cli")


@dataclass(frozen=True, slots=True)
class _CliPaths:
    """Validated input, custody, and destination paths."""

    projection: Path
    binding: Path
    output_dir: Path
    trust: Path
    witness_dir: Path | None
    registration: Path
    revision: tuple[Path, Path] | None = None


@dataclass(frozen=True, slots=True)
class _CliRequest:
    """Validated paths and timestamps parsed from CLI options."""

    paths: _CliPaths
    cutoff_ts: str
    exported_ts: str


@dataclass(frozen=True, slots=True)
class _BotDeps:
    """Lazily imported Bot contract, profile, and experiment modules."""

    cfg: Any
    cjson: Any
    digests: Any
    exp: Any
    rec: Any
    profiles: Any
    mat_profiles: Any


@dataclass(frozen=True, slots=True)
class _BridgeMeta:
    """Immutable partition identity bound to one witness bridge."""

    experiment_id: str
    batch_id: str
    holder_ref: str
    process_identity: str
    generation: int
    request_digests: Mapping[str, str]
    deps: _BotDeps


@dataclass(slots=True)
class _BridgeState:
    """Mutable stream watermark tracking for one witness bridge."""

    registered: set[str] = field(default_factory=set)
    dispatched: set[str] = field(default_factory=set)
    pending_seq: dict[tuple[str, str, str], int] = field(default_factory=dict)


def _ensure_import_paths() -> None:
    for entry in (str(REPO_ROOT / "src"), str(REPO_ROOT)):
        if entry not in sys.path:
            sys.path.insert(0, entry)


def _run_coro(coro: Any) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _load_deps() -> _BotDeps:
    _ensure_import_paths()
    imp = importlib.import_module
    return _BotDeps(
        cfg=imp("mcp_server_phytomni.contracts.bot_run_config"),
        cjson=imp("mcp_server_phytomni.contracts.canonical_json"),
        digests=imp("mcp_server_phytomni.contracts.run_digests"),
        exp=imp("mcp_server_phytomni.experiments"),
        rec=imp("mcp_server_phytomni.experiments.recording"),
        profiles=imp("mcp_server_phytomni.agents.shared.profiles"),
        mat_profiles=imp("scripts._c5_matrix_profiles"),
    )


def _utc_ms(moment: datetime) -> str:
    return (
        moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.")
        + f"{moment.microsecond // 1000:03d}Z"
    )


def _make_clock(start: datetime = _CLOCK_ORIGIN) -> Callable[[], str]:
    cur = start

    def _next() -> str:
        nonlocal cur
        val = _utc_ms(cur)
        cur += timedelta(seconds=1)
        return val

    return _next


def _assert_no_symlinks(path: Path, err_path: str) -> None:
    raw = str(path)
    if not raw or "\x00" in raw:
        _abort("invalid_path", err_path)
    try:
        for base in (path, Path(os.path.abspath(path))):
            for node in (base, *base.parents):
                if node.is_symlink():
                    _abort("invalid_path", err_path)
    except OSError:
        _abort("invalid_path", err_path)


def _check_new_dest(path: Path, err_path: str) -> None:
    _assert_no_symlinks(path, err_path)
    if _stat_mode(path, err_path) is not None:
        _abort("destination_exists", err_path)
    p_mode = _stat_mode(path.parent, err_path)
    if p_mode is None or not stat.S_ISDIR(p_mode):
        _abort("invalid_path", err_path)


def _check_ts_window(cutoff_ts: Any, exported_ts: Any, prefix: str) -> None:
    for val, label in ((cutoff_ts, "cutoff_ts"), (exported_ts, "exported_ts")):
        if not isinstance(val, str) or not _TS_RE.fullmatch(val):
            _abort("invalid_format", f"{prefix}.{label}")
    if exported_ts < cutoff_ts:
        _abort("invalid_evidence_timeline", f"{prefix}.exported_ts")


def _stat_mode(path: Path, err_path: str) -> int | None:
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return None
    except OSError:
        _abort("invalid_path", err_path)
    return info.st_mode


def _abs_path(path: Path) -> Path:
    return Path(os.path.abspath(path))


def _paths_overlap(first: Path, second: Path) -> bool:
    a, b = _abs_path(first), _abs_path(second)
    return a == b or a.is_relative_to(b) or b.is_relative_to(a)


def _read_bounded_file(path: Path, err_path: str) -> bytes:
    _assert_no_symlinks(path, err_path)
    flags = os.O_RDONLY
    for flag_name in ("O_NOFOLLOW", "O_NONBLOCK", "O_CLOEXEC"):
        flags |= getattr(os, flag_name, 0)
    fd = -1
    try:
        fd = os.open(path, flags)
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            _abort("invalid_path", err_path)
        if info.st_size > _MAX_INPUT_BYTES:
            _abort("file_too_large", err_path)
        with os.fdopen(fd, "rb") as stream:
            fd = -1
            data = stream.read(_MAX_INPUT_BYTES + 1)
    except OSError as exc:
        code = "invalid_path" if exc.errno == errno.ELOOP else "missing_file"
        _abort(code, err_path)
    finally:
        if fd >= 0:
            os.close(fd)
    if len(data) > _MAX_INPUT_BYTES:
        _abort("file_too_large", err_path)
    return data


def _read_strict_object(
    path: Path, err_path: str, deps: _BotDeps
) -> dict[str, Any]:
    raw = _read_bounded_file(path, err_path)
    try:
        obj = deps.cjson.load_strict_json_bytes(raw)
    except deps.cjson.CanonicalJsonError as exc:
        code = (
            "duplicate_key" if "duplicate key" in str(exc) else "invalid_json"
        )
        _abort(code, err_path)
    if not isinstance(obj, dict):
        _abort("invalid_type", err_path)
    return obj


def _write_registration_atomic(
    dest: Path, payload: bytes, err_path: str
) -> None:
    _assert_no_symlinks(dest, err_path)
    if _stat_mode(dest, err_path) is not None:
        _abort("destination_exists", err_path)
    if not dest.parent.is_dir():
        _abort("invalid_path", err_path)
    tmp_path: Path | None = None
    committed = False
    try:
        fd, raw_name = tempfile.mkstemp(prefix=".c5-mreg-", dir=dest.parent)
        tmp_path = Path(raw_name)
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        if _stat_mode(dest, err_path) is not None:
            _abort("destination_exists", err_path)
        os.replace(tmp_path, dest)
        committed = True
        dir_fd = os.open(dest.parent, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except OSError:
        _abort("publish_failed", err_path)
    finally:
        if not committed and tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)


def _resolve_head_commit(repo_root: Path = REPO_ROOT) -> str:
    cmd = ("git", "-C", str(repo_root), "rev-parse", "HEAD")
    try:
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    except OSError:
        _abort("producer_commit_unavailable", "repo.head")
    if proc.returncode != 0:
        _abort("producer_commit_unavailable", "repo.head")
    sha = proc.stdout.strip()
    if len(sha) != 40 or any(ch not in "0123456789abcdef" for ch in sha):
        _abort("invalid_commit_sha", "repo.producer_commit")
    return sha


def _resolve_contract_sha(repo_root: Path = REPO_ROOT) -> str:
    raw = _read_bounded_file(
        repo_root / _CONTRACT_MANIFEST_REL, "contract.manifest"
    )
    return hashlib.sha256(raw).hexdigest()


class _MatrixWitnessBridge:
    """Adapt ``WitnessSink`` callbacks onto Task 10 ``WitnessCustodian``."""

    def __init__(self, custodian: Any, meta: _BridgeMeta) -> None:
        self._custodian = custodian
        self._meta = meta
        self._state = _BridgeState()

    def pre_register_cells(self, plan: Row, producer_id: str) -> None:
        """Pre-register zero-seq streams for every assigned cell."""
        for cell in plan["assigned_cells"]:
            cid = str(cell["cell_id"])
            sid = self._meta.deps.rec.derive_scoped_id("stream", cid)
            self._ensure_stream(cid, producer_id, sid, 0)

    def _ensure_stream(
        self, cell_id: str, producer_id: str, stream_id: str, last_seq: int
    ) -> None:
        payload = self._meta.deps.cfg.freeze_row(
            {
                "experiment_id": self._meta.experiment_id,
                "batch_id": self._meta.batch_id,
                "cell_id": cell_id,
                "producer_id": producer_id,
                "stream_id": stream_id,
                "metering_boundary": "synthetic_transport",
                "last_seq": last_seq,
            }
        )
        self._custodian.register_stream(payload)
        self._state.registered.add(stream_id)

    def register_stream(self, stream: Row) -> None:
        """Track stream watermark without double-counting dispatch seq."""
        cid = str(stream["cell_id"])
        pid = str(stream["producer_id"])
        sid = str(stream["stream_id"])
        target_seq = int(stream["last_seq"])
        skey = (cid, pid, sid)
        if sid not in self._state.registered:
            self._ensure_stream(cid, pid, sid, 0)
        prev = self._state.pending_seq.get(skey, 0)
        self._state.pending_seq[skey] = max(prev, target_seq)
        if sid in self._state.dispatched and target_seq > 0:
            self._ensure_stream(cid, pid, sid, target_seq)

    def record_dispatch(self, dispatch: Row) -> None:
        """Forward outbound send attempt to Task 10 ``WitnessCustodian``."""
        cid, pid, sid = (
            str(dispatch["cell_id"]),
            str(dispatch["producer_id"]),
            str(dispatch["stream_id"]),
        )
        did, cat = str(dispatch["dispatch_id"]), str(dispatch["call_category"])
        conf, ts = str(dispatch["dispatch_confirmation"]), str(dispatch["ts"])
        if sid not in self._state.registered:
            self._ensure_stream(cid, pid, sid, 0)
        settle = {
            "confirmed_sent": "settled_consumed",
            "proved_unsent": "settled_released",
        }.get(conf, "pending_unknown")
        deps = self._meta.deps
        row = deps.cfg.freeze_row(
            {
                "experiment_id": self._meta.experiment_id,
                "batch_id": self._meta.batch_id,
                "cell_id": cid,
                "turn_id": deps.rec.derive_scoped_id("turn", cid, "-1"),
                "turn_seq": 1,
                "run_id": str(dispatch["run_id"]),
                "producer_id": pid,
                "stream_id": sid,
                "call_id": str(dispatch["call_id"]),
                "attempt_no": int(dispatch["attempt_no"]),
                "dispatch_id": did,
                "permit_id": deps.rec.derive_scoped_id("perm", did),
                "generation": self._meta.generation,
                "halt_version": 0,
                "holder_ref": self._meta.holder_ref,
                "process_identity": self._meta.process_identity,
                "metering_boundary": "synthetic_transport",
                "call_category": cat,
                "counts_against_tool_budget": cat not in _NON_TOOL_CATS,
                "request_digest": (
                    self._meta.request_digests.get(cid)
                    or deps.rec.hash_canonical_json(
                        {"cell_id": cid, "dispatch_id": did},
                        "witness.request_digest",
                    )
                ),
                "recorded_ts": ts,
                "dispatch_confirmation": conf,
                "outcome": str(dispatch["outcome"]),
                "settlement_state": settle,
                "settled_ts": ts,
            }
        )
        self._custodian.record_dispatch(row)
        self._state.dispatched.add(sid)
        pending = self._state.pending_seq.get((cid, pid, sid), 0)
        if pending > 1:
            self._ensure_stream(cid, pid, sid, pending)

    def close_boundary(self, cutoff: Row) -> Row:
        """Close custodian boundary and return read-only 2-key exporter ref."""
        receipt = self._custodian.close_boundary(cutoff)
        return self._meta.deps.exp.extract_exporter_reference(receipt)


def build_matrix_profiles(
    *,
    registry: Any | None = None,
    deployment_manifest: Mapping[str, Mapping[str, Any]] | None = None,
) -> Row:
    """Build the finite server-owned C5 matrix profile catalog."""
    deps = _load_deps()
    return deps.mat_profiles.build_matrix_profiles_impl(
        deps, registry=registry, deployment_manifest=deployment_manifest
    )


async def default_synthetic_matrix_executor(
    cell_input: Row, context: RunContext
) -> Row:
    """Deterministic offline double sharing ``execute_projection``."""
    return _load_deps().mat_profiles.default_synthetic_matrix_executor_impl(
        cell_input, context, _load_deps(), _abort
    )


def _open_witness_bridge(
    plan: Row,
    trust: Row,
    witness_dir: Path | None,
    profs: Mapping[str, Row],
    deps: _BotDeps,
) -> _MatrixWitnessBridge:
    exp_id, batch_id = str(plan["experiment_id"]), str(plan["batch_id"])
    assigned = tuple(str(c["cell_id"]) for c in plan["assigned_cells"])
    common = {
        "experiment_id": exp_id,
        "batch_id": batch_id,
        "witness_ref": deps.rec.derive_scoped_id("wit", batch_id),
        "assigned_cell_ids": assigned,
    }
    custodian = (
        deps.exp.WitnessCustodian(**common, witness_dir=witness_dir)
        if witness_dir is not None
        else deps.exp.InMemoryWitnessCustodian(**common)
    )
    holder = str(trust["holder_ref"])
    gen = deps.rec.require_int(
        trust["authority_generation"], "trust.authority_generation", minimum=1
    )
    req_digs = deps.mat_profiles.compute_cell_request_digests(
        plan, profs, deps
    )
    bridge = _MatrixWitnessBridge(
        custodian,
        _BridgeMeta(
            experiment_id=exp_id,
            batch_id=batch_id,
            holder_ref=holder,
            process_identity=deps.exp.mint_process_identity(holder),
            generation=gen,
            request_digests=req_digs,
            deps=deps,
        ),
    )
    bridge.pre_register_cells(plan, MATRIX_PRODUCER_ID)
    return bridge


@dataclass(frozen=True, slots=True)
class _SealInputs:
    """Grouped execution outputs passed into boundary closing and sealing."""

    plan: Row
    binding: Row
    snapshot: Row
    witness_bridge: _MatrixWitnessBridge
    commit_sha: str


def _close_and_seal_pack(
    inputs: _SealInputs,
    output_dir: Path,
    options: Mapping[str, Any],
    deps: _BotDeps,
) -> Row:
    cutoff_ts = str(options.get("cutoff_ts", DEFAULT_CUTOFF_TS))
    exported_ts = str(options.get("exported_ts", DEFAULT_EXPORTED_TS))
    exporter_ref = inputs.witness_bridge.close_boundary(
        deps.cfg.freeze_row(
            {
                "experiment_id": str(inputs.plan["experiment_id"]),
                "batch_id": str(inputs.plan["batch_id"]),
                "observation_id": str(inputs.binding["observation_id"]),
                "cutoff_ts": cutoff_ts,
                "assigned_cell_ids": tuple(
                    str(c["cell_id"]) for c in inputs.plan["assigned_cells"]
                ),
            }
        )
    )
    contract_sha = (
        options.get("contract_manifest_sha256") or _resolve_contract_sha()
    )
    registration = deps.exp.seal_batch(
        inputs.snapshot,
        output_dir,
        witness_ref=str(exporter_ref["witness_ref"]),
        witness_manifest_sha256=str(exporter_ref["witness_manifest_sha256"]),
        contract_manifest_sha256=contract_sha,
        producer_commit=inputs.commit_sha,
        observation_id=str(inputs.binding["observation_id"]),
        cutoff_ts=cutoff_ts,
        exported_ts=exported_ts,
    )
    reg_path = options.get("registration_path")
    if reg_path is not None:
        reg_bytes = (
            deps.rec.encode_canonical_json(
                deps.cfg.thaw_row(registration), "registration"
            )
            + b"\n"
        )
        _write_registration_atomic(reg_path, reg_bytes, "registration")
    return registration


def execute_matrix_pack(
    projection_bytes: bytes,
    binding: Row,
    trust: Row,
    output_dir: Path,
    **options: Unpack[MatrixPackOptions],
) -> Row:
    """Validate projection, run ``execute_projection``, witness, and seal."""
    deps = _load_deps()
    deps.rec.validate_option_keys(
        options, required=frozenset(), allowed=_MATRIX_OPT_KEYS, prefix="opt"
    )
    _check_new_dest(output_dir, "dest")
    reg_path = options.get("registration_path")
    if reg_path is not None:
        _check_new_dest(reg_path, "registration")
    _check_ts_window(
        options.get("cutoff_ts", DEFAULT_CUTOFF_TS),
        options.get("exported_ts", DEFAULT_EXPORTED_TS),
        "seal",
    )
    profs = options.get("allowed_profiles") or build_matrix_profiles()
    commit_sha = options.get("producer_commit") or _resolve_head_commit()
    shas = dict(options.get("expected_shas") or {"producer_sha": commit_sha})
    plan = deps.exp.read_projection(
        projection_bytes,
        binding,
        trust,
        allowed_profiles=profs,
        expected_shas=shas,
        trust_registry=options.get("trust_registry"),
        now_ts=options.get("now_ts") or _utc_ms(datetime.now(UTC)),
    )
    if trust["contract_version"] != int(deps.cfg.SCHEMA_VERSION):
        _abort("invalid_contract_version", "trust.contract_version")
    if trust["allowed_scope"] != "offline_synthetic":
        _abort("disallowed_scope", "trust.allowed_scope")
    witness_bridge = _open_witness_bridge(
        plan, trust, options.get("witness_dir"), profs, deps
    )
    ctx = deps.exp.RunContext(
        projection=plan,
        executor=options.get("executor") or default_synthetic_matrix_executor,
        recorder=deps.exp.Recorder(),
        clock=_make_clock(),
        allowed_profiles=profs,
        observation_mode="synthetic",
        producer_id=MATRIX_PRODUCER_ID,
        witness=witness_bridge,
    )
    snapshot = _run_coro(deps.exp.execute_projection(plan, ctx))
    return _close_and_seal_pack(
        _SealInputs(plan, binding, snapshot, witness_bridge, commit_sha),
        output_dir,
        options,
        deps,
    )


def _build_parser() -> _StrictParser:
    parser = _StrictParser(
        prog="run_model_workflow_matrix",
        allow_abbrev=False,
        description="Run a validated C5 projection and seal an 8-file pack.",
    )
    add = parser.add_argument
    add("--projection", type=Path, required=True, help="Projection JSON path.")
    add("--binding", type=Path, required=True, help="External binding path.")
    add("--output-dir", type=Path, required=True, help="New pack directory.")
    add("--synthetic", action="store_true", help="Authorize offline double.")
    add("--test-witness-dir", type=Path, default=None, help="Test witness.")
    add("--registration-out", type=Path, default=None, help="Out-of-band reg.")
    add("--revise-from", type=Path, default=None, help="Prior sealed pack.")
    add(
        "--revision-evidence",
        type=Path,
        default=None,
        help="Revision evidence JSON.",
    )
    add("--cutoff-ts", default=DEFAULT_CUTOFF_TS, help="UTC ms cutoff ts.")
    add("--exported-ts", default=DEFAULT_EXPORTED_TS, help="UTC ms export ts.")
    return parser


def _validate_witness_path(
    wit_dir: Path,
    forbidden_paths: tuple[Path, ...],
) -> None:
    _assert_no_symlinks(wit_dir, "cli.test_witness_dir")
    for forbidden in forbidden_paths:
        if _paths_overlap(wit_dir, forbidden):
            _abort("witness_inside_run_dir", "cli.test_witness_dir")
    w_mode = _stat_mode(wit_dir, "cli.test_witness_dir")
    if w_mode is not None:
        if not stat.S_ISDIR(w_mode):
            _abort("invalid_path", "cli.test_witness_dir")
        if list(wit_dir.iterdir()):
            _abort("witness_dir_not_empty", "cli.test_witness_dir")


def _validate_trust_env(ns: argparse.Namespace) -> Path:
    is_testing = os.environ.get(_TESTING_ENV) == "1"
    raw_trust = os.environ.get(_TRUST_ENV, "")
    if not is_testing:
        if raw_trust:
            _abort("test_trust_requires_testing_env", f"env.{_TRUST_ENV}")
        if ns.test_witness_dir is not None:
            _abort("test_witness_requires_testing_env", "cli.test_witness_dir")
        _abort("missing_trust_lock", f"env.{_TRUST_ENV}")
    if not raw_trust.strip() or "\x00" in raw_trust:
        _abort("missing_trust_lock", f"env.{_TRUST_ENV}")
    trust_path = Path(raw_trust)
    _assert_no_symlinks(trust_path, f"env.{_TRUST_ENV}")
    t_mode = _stat_mode(trust_path, f"env.{_TRUST_ENV}")
    if t_mode is None or not stat.S_ISREG(t_mode):
        _abort("missing_trust_file", f"env.{_TRUST_ENV}")
    return trust_path


def _validate_cli_request(argv: Sequence[str] | None) -> _CliRequest:
    ns = _build_parser().parse_args(argv)
    if not ns.synthetic:
        _abort("live_authorization_required", "cli.authorization")
    trust = _validate_trust_env(ns)
    proj, bind, out = ns.projection, ns.binding, ns.output_dir
    wit, reg = ns.test_witness_dir, ns.registration_out or (
        out.parent / "registration.json"
    )
    _assert_no_symlinks(proj, "cli.projection")
    _assert_no_symlinks(bind, "cli.binding")
    _check_new_dest(out, "cli.output_dir")
    _check_new_dest(reg, "cli.registration_out")
    _check_ts_window(ns.cutoff_ts, ns.exported_ts, "cli")
    if any(_paths_overlap(trust, p) for p in (proj.parent, bind.parent, out)):
        _abort("trust_inside_run_dir", f"env.{_TRUST_ENV}")
    if _paths_overlap(reg, out) or _paths_overlap(reg, trust):
        _abort("registration_inside_output_dir", "cli.registration_out")
    if wit is not None:
        _validate_witness_path(
            wit, (out, proj.parent, bind.parent, trust, reg)
        )
    rev_from, rev_ev = ns.revise_from, ns.revision_evidence
    if (rev_from is None) != (rev_ev is None):
        _abort("invalid_arguments", "cli")
    revision: tuple[Path, Path] | None = None
    if rev_from is not None and rev_ev is not None:
        _assert_no_symlinks(rev_from, "cli.revise_from")
        _assert_no_symlinks(rev_ev, "cli.revision_evidence")
        rev_forbidden = (out, trust, reg, *((wit,) if wit is not None else ()))
        if any(_paths_overlap(rev_from, p) for p in rev_forbidden):
            _abort("invalid_path", "cli.revise_from")
        if any(_paths_overlap(rev_ev, p) for p in rev_forbidden):
            _abort("invalid_path", "cli.revision_evidence")
        revision = (rev_from, rev_ev)
    paths = _CliPaths(proj, bind, out, trust, wit, reg, revision)
    return _CliRequest(paths, str(ns.cutoff_ts), str(ns.exported_ts))


def _emit_cli_error(code: str, path: str) -> int:
    sys.stderr.write(f"{code} at {path}\n")
    return 2


def _run_cli_revision(
    req: _CliRequest,
    proj_bytes: bytes,
    binding: Mapping[str, Any],
    trust_pair: tuple[dict[str, Any], tuple[Row, ...] | None],
    deps: _BotDeps,
) -> None:
    if req.paths.revision is None:
        _abort("invalid_arguments", "cli")
    trust, trust_reg = trust_pair
    profs = build_matrix_profiles()
    commit_sha = _resolve_head_commit()
    plan = deps.exp.read_projection(
        proj_bytes,
        binding,
        trust,
        allowed_profiles=profs,
        expected_shas={"producer_sha": commit_sha},
        trust_registry=trust_reg,
        now_ts=_utc_ms(datetime.now(UTC)),
    )
    if trust["contract_version"] != int(deps.cfg.SCHEMA_VERSION):
        _abort("invalid_contract_version", "trust.contract_version")
    if trust["allowed_scope"] != "offline_synthetic":
        _abort("disallowed_scope", "trust.allowed_scope")
    rev_from, rev_ev = req.paths.revision
    ev_obj = _read_strict_object(rev_ev, "revision_evidence", deps)
    deps.mat_profiles.revise_matrix_pack_impl(
        (rev_from, req.paths.output_dir, req.paths.registration),
        ev_obj,
        (plan, binding, trust, commit_sha, _resolve_contract_sha()),
        deps,
        (_write_registration_atomic, _abort),
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the official C5 matrix CLI and return 0 on success or 2 on error."""
    try:
        req = _validate_cli_request(argv)
    except _MatrixCliError as exc:
        return _emit_cli_error(exc.code, exc.path)
    deps = _load_deps()
    try:
        proj_bytes = _read_bounded_file(req.paths.projection, "projection")
        binding = _read_strict_object(req.paths.binding, "binding", deps)
        raw_trust = _read_strict_object(req.paths.trust, "trust", deps)
        trust, trust_reg = deps.mat_profiles.resolve_trust_for_binding(
            raw_trust, binding, deps, _abort
        )
        if req.paths.revision is not None:
            _run_cli_revision(
                req, proj_bytes, binding, (trust, trust_reg), deps
            )
        else:
            execute_matrix_pack(
                proj_bytes,
                binding,
                trust,
                req.paths.output_dir,
                witness_dir=req.paths.witness_dir,
                registration_path=req.paths.registration,
                trust_registry=trust_reg,
                cutoff_ts=req.cutoff_ts,
                exported_ts=req.exported_ts,
            )
    except (
        _MatrixCliError,
        deps.exp.ExperimentError,
        deps.cfg.RunConfigContractError,
    ) as exc:
        return _emit_cli_error(exc.code, exc.path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
