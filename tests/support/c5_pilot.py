# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Offline single-turn 2-arm C5 pilot CLI for cross-repo round-trip tests.

Keeps top-level imports strictly stdlib-only so running without
``PHYTOMNI_TESTING=1`` exits cleanly before importing ``mcp_server_phytomni``
(preventing ``load_env_file()`` from touching any local ``.env`` file).
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import errno
import hashlib
import importlib
import json
import os
import stat
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, NoReturn

if TYPE_CHECKING:
    from mcp_server_phytomni.contracts.bot_run_config import Row
    from mcp_server_phytomni.experiments import ExperimentError, RunContext

__all__ = [
    "DEFAULT_CUTOFF_TS",
    "DEFAULT_EXPORTED_TS",
    "PILOT_ALLOWED_PROFILES",
    "PILOT_BATCH_ID",
    "PILOT_EXPERIMENT_ID",
    "PILOT_OBSERVATION_ID",
    "PILOT_PRODUCER_ID",
    "PILOT_PROMPT_CANARY",
    "PilotWitnessSink",
    "main",
    "resolve_contract_manifest_sha256",
    "resolve_producer_commit",
    "run_pilot",
]

PILOT_EXPERIMENT_ID: Final[str] = "exp-c5-pilot-01"
PILOT_BATCH_ID: Final[str] = "batch-pilot-1"
PILOT_OBSERVATION_ID: Final[str] = "obs-pilot-1"
PILOT_PRODUCER_ID: Final[str] = "bot-c5-pilot"
PILOT_PROMPT_CANARY: Final[str] = "SECRET_PILOT_PROMPT_CANARY_7731"

DEFAULT_CUTOFF_TS: Final[str] = "2026-12-19T01:00:00.000Z"
DEFAULT_EXPORTED_TS: Final[str] = "2026-12-19T01:01:00.000Z"

_SCHEMA_VERSION: Final[int] = 1
_MAX_READ_BYTES: Final[int] = 16 * 1024 * 1024
_CLOCK_START_UTC: Final[datetime] = datetime(
    2026, 12, 19, 0, 10, 0, tzinfo=UTC
)
_TESTING_ENV_VAR: Final[str] = "PHYTOMNI_TESTING"
_TRUST_ENV_VAR: Final[str] = "C5_TEST_TRUST"
_WITNESS_ENV_VAR: Final[str] = "C5_TEST_WITNESS_DIR"
_EXPECTED_RUN_ENTRIES: Final[list[str]] = ["binding.json", "projection.json"]
_REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[2]
_CONTRACT_MANIFEST_REL: Final[Path] = Path(
    "docs/contracts/bot-run-config/v1/MANIFEST.sha256"
)


class _PilotError(ValueError):
    """Sanitized pilot boundary error carrying only a safe code and path."""

    def __init__(self, code: str, path: str) -> None:
        super().__init__(f"{code} at {path}")
        self.code = code
        self.path = path


def _fail(code: str, path: str) -> NoReturn:
    raise _PilotError(code, path) from None


def _freeze_local(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType(
            {str(k): _freeze_local(v) for k, v in value.items()}
        )
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_local(item) for item in value)
    return value


def _thaw_local(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _thaw_local(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_thaw_local(item) for item in value]
    return value


def _encode_json_bytes(value: Any, err_path: str) -> bytes:
    try:
        encoded = json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        return encoded.encode("utf-8")
    except (TypeError, ValueError, UnicodeEncodeError):
        _fail("invalid_format", err_path)


def _format_utc_ms(moment: datetime) -> str:
    return (
        moment.strftime("%Y-%m-%dT%H:%M:%S.")
        + f"{moment.microsecond // 1000:03d}Z"
    )


def _make_pilot_clock(
    start: datetime = _CLOCK_START_UTC,
) -> Callable[[], str]:
    current = start

    def _tick() -> str:
        nonlocal current
        stamp = _format_utc_ms(current)
        current += timedelta(seconds=1)
        return stamp

    return _tick


def _make_pilot_profile(
    *,
    model_profile: str,
    model_name: str,
    deployment_version: str,
    deployment_digest: str,
) -> dict[str, Any]:
    return {
        "workflow_profile": "chat-direct-v1",
        "model_profile": model_profile,
        "workflow_version": "wf-chat-direct-v1",
        "selected_agent": "ChatAgent",
        "stage_key": "chat_generate",
        "role_key": "primary_generation",
        "requested_model": model_name,
        "bound_model": model_name,
        "deployment_verified_version": deployment_version,
        "deployment_evidence_digest": deployment_digest,
        "prompt_templates": (
            {"template_id": "tpl-chat-pilot-v1", "sha256": "b" * 64},
        ),
        "tool_permissions": (),
        "retry_policy": {"max_attempts": 1, "backoff": "none"},
        "generation_params": {
            "frequency_penalty": 0.0,
            "max_tokens": 256,
            "missing_evidence_reasons": (),
            "n": 1,
            "presence_penalty": 0.0,
            "reasoning_effort": None,
            "response_format_type": "text",
            "temperature": 0.2,
            "top_p": 0.9,
        },
    }


PILOT_ALLOWED_PROFILES: Final[Row] = _freeze_local(
    {
        "cfg-pilot-chat-a-v1": _make_pilot_profile(
            model_profile="model-profile-a",
            model_name="phyto-model-a",
            deployment_version="dep-pilot-a-v1",
            deployment_digest="e" * 64,
        ),
        "cfg-pilot-chat-b-v1": _make_pilot_profile(
            model_profile="model-profile-b",
            model_name="phyto-model-b",
            deployment_version="dep-pilot-b-v1",
            deployment_digest="f" * 64,
        ),
    }
)


@dataclass(frozen=True, slots=True)
class _BotRuntime:
    """Lazily imported Bot contract and experiment runtime modules."""

    cfg: Any
    cjson: Any
    exp: Any
    rec: Any
    experiment_error: type[ExperimentError]


@dataclass(frozen=True, slots=True)
class _PilotArgs:
    """Validated CLI arguments for the offline single-turn C5 pilot."""

    run_dir: Path
    cutoff_ts: str
    exported_ts: str


@dataclass(frozen=True, slots=True)
class _PilotSession:
    """Verified inputs and external paths bound before pilot dispatch."""

    args: _PilotArgs
    witness_dir: Path
    producer_commit: str
    contract_sha: str
    observation_id: str
    projection: Row


class _SafeArgumentParser(argparse.ArgumentParser):
    """Argument parser that emits only sanitized ``_PilotError`` codes."""

    def error(self, message: str) -> NoReturn:
        del message
        _fail("invalid_arguments", "cli")


def _load_runtime() -> _BotRuntime:
    cfg: Any = importlib.import_module(
        "mcp_server_phytomni.contracts.bot_run_config"
    )
    cjson: Any = importlib.import_module(
        "mcp_server_phytomni.contracts.canonical_json"
    )
    exp: Any = importlib.import_module("mcp_server_phytomni.experiments")
    rec: Any = importlib.import_module(
        "mcp_server_phytomni.experiments.recording"
    )
    return _BotRuntime(
        cfg=cfg,
        cjson=cjson,
        exp=exp,
        rec=rec,
        experiment_error=exp.ExperimentError,
    )


def _reject_symlinks(path: Path, err_path: str) -> None:
    try:
        for candidate in (path, Path(os.path.abspath(path))):
            for node in (candidate, *candidate.parents):
                if node.is_symlink():
                    _fail("invalid_path", err_path)
    except OSError:
        _fail("invalid_path", err_path)


def _safe_resolve(path: Path, *, strict: bool, err_path: str) -> Path:
    try:
        return path.resolve(strict=strict)
    except OSError:
        _fail("invalid_path", err_path)


def _safe_list_dir(directory: Path, err_path: str) -> list[str]:
    try:
        return sorted(entry.name for entry in directory.iterdir())
    except OSError:
        _fail("invalid_path", err_path)


def _safe_stat_mode(path: Path, err_path: str) -> int | None:
    try:
        return path.lstat().st_mode
    except FileNotFoundError:
        return None
    except OSError:
        _fail("invalid_path", err_path)


def _fsync_dir(directory: Path, err_path: str) -> None:
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    try:
        dir_fd = os.open(directory, flags)
    except OSError:
        _fail("publish_failed", err_path)
    try:
        os.fsync(dir_fd)
    except OSError:
        _fail("publish_failed", err_path)
    finally:
        os.close(dir_fd)


def _read_regular_bytes(
    path: Path,
    err_path: str,
    *,
    max_bytes: int = _MAX_READ_BYTES,
) -> bytes:
    _reject_symlinks(path, err_path)
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        code = "invalid_path" if exc.errno == errno.ELOOP else "missing_file"
        _fail(code, err_path)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            _fail("invalid_path", err_path)
        if info.st_size > max_bytes:
            _fail("file_too_large", err_path)
        with os.fdopen(fd, "rb") as handle:
            fd = -1
            payload = handle.read(max_bytes + 1)
    except OSError:
        _fail("read_failed", err_path)
    finally:
        if fd >= 0:
            os.close(fd)
    if len(payload) > max_bytes:
        _fail("file_too_large", err_path)
    return payload


def _load_json_object(
    path: Path, err_path: str, runtime: _BotRuntime
) -> dict[str, Any]:
    raw = _read_regular_bytes(path, err_path)
    try:
        parsed = runtime.cjson.load_strict_json_bytes(raw)
    except runtime.cjson.CanonicalJsonError as exc:
        code = (
            "duplicate_key" if "duplicate key" in str(exc) else "invalid_json"
        )
        _fail(code, err_path)
    if not isinstance(parsed, dict):
        _fail("invalid_type", err_path)
    return parsed


def _write_exclusive_file(path: Path, payload: bytes, err_path: str) -> None:
    _reject_symlinks(path, err_path)
    flags = (
        os.O_WRONLY
        | os.O_CREAT
        | os.O_EXCL
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    fd = -1
    try:
        fd = os.open(path, flags, 0o600)
        with os.fdopen(fd, "wb") as handle:
            fd = -1
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError:
        _fail("destination_exists", err_path)
    except OSError as exc:
        code = "invalid_path" if exc.errno == errno.ELOOP else "publish_failed"
        _fail(code, err_path)
    finally:
        if fd >= 0:
            os.close(fd)


def _atomic_write_bytes(dest: Path, payload: bytes, err_path: str) -> None:
    _reject_symlinks(dest, err_path)
    if _safe_stat_mode(dest, err_path) is not None:
        _fail("destination_exists", err_path)
    tmp_path: Path | None = None
    committed = False
    try:
        fd, raw_name = tempfile.mkstemp(prefix=".c5-reg-", dir=dest.parent)
        tmp_path = Path(raw_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                fd = -1
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
        finally:
            if fd >= 0:
                os.close(fd)
        if _safe_stat_mode(dest, err_path) is not None:
            _fail("destination_exists", err_path)
        os.replace(tmp_path, dest)
        committed = True
    except OSError:
        _fail("publish_failed", err_path)
    finally:
        if not committed and tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)
    _fsync_dir(dest.parent, err_path)


class PilotWitnessSink:
    """Independent C5 pilot witness writing exclusively outside ``run_dir``."""

    def __init__(
        self,
        witness_dir: Path,
        *,
        witness_ref: str = "wit-batch-pilot-1",
    ) -> None:
        self._witness_dir = witness_dir
        self._witness_ref = witness_ref
        self._watermarks: dict[tuple[str, str, str], int] = {}
        self._sends: list[Row] = []

    def register_stream(self, stream: Row) -> None:
        """Register or advance one cell-scoped stream watermark."""
        stream_key = (
            str(stream["cell_id"]),
            str(stream["producer_id"]),
            str(stream["stream_id"]),
        )
        self._watermarks[stream_key] = max(
            self._watermarks.get(stream_key, 0),
            int(stream["last_seq"]),
        )

    def record_dispatch(self, dispatch: Row) -> None:
        """Record one outbound send attempt at the independent boundary."""
        self._sends.append(_freeze_local(dispatch))

    def close_boundary(self, cutoff: Row) -> Row:
        """Exclusively persist streams, sends, and witness outside delivery."""
        err_path = f"env.{_WITNESS_ENV_VAR}"
        _reject_symlinks(self._witness_dir, err_path)
        mode = _safe_stat_mode(self._witness_dir, err_path)
        if mode is None:
            try:
                self._witness_dir.mkdir(parents=True, exist_ok=False)
            except OSError:
                _fail("publish_failed", err_path)
        elif not stat.S_ISDIR(mode):
            _fail("invalid_path", err_path)
        elif _safe_list_dir(self._witness_dir, err_path):
            _fail("witness_dir_not_empty", err_path)
        _reject_symlinks(self._witness_dir, err_path)

        directory = [
            {
                "cell_id": cid,
                "producer_id": pid,
                "stream_id": sid,
                "last_seq": last_seq,
            }
            for (cid, pid, sid), last_seq in sorted(self._watermarks.items())
        ]
        _write_exclusive_file(
            self._witness_dir / "streams.json",
            _encode_json_bytes(directory, "witness.streams") + b"\n",
            "witness.streams",
        )
        sends_blob = b"".join(
            _encode_json_bytes(_thaw_local(row), "witness.sends") + b"\n"
            for row in self._sends
        )
        _write_exclusive_file(
            self._witness_dir / "sends.jsonl",
            sends_blob,
            "witness.sends",
        )
        witness_doc = {
            "batch_id": str(cutoff["batch_id"]),
            "experiment_id": str(cutoff["experiment_id"]),
            "observed_dispatches": sorted(
                str(row["dispatch_id"]) for row in self._sends
            ),
            "schema_version": _SCHEMA_VERSION,
            "stream_directory": directory,
            "witness_ref": self._witness_ref,
        }
        witness_bytes = (
            _encode_json_bytes(witness_doc, "witness.manifest") + b"\n"
        )
        _write_exclusive_file(
            self._witness_dir / "witness.json",
            witness_bytes,
            "witness.manifest",
        )
        _fsync_dir(self._witness_dir, err_path)
        return _freeze_local(
            {
                "witness_ref": self._witness_ref,
                "witness_manifest_sha256": hashlib.sha256(
                    witness_bytes
                ).hexdigest(),
            }
        )


def resolve_producer_commit(repo_root: Path = _REPO_ROOT) -> str:
    """Return the real 40-hex ``HEAD`` commit SHA of ``repo_root``."""
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        _fail("producer_commit_unavailable", "repo.head")
    if proc.returncode != 0:
        _fail("producer_commit_unavailable", "repo.head")
    sha = proc.stdout.strip()
    if len(sha) != 40 or any(ch not in "0123456789abcdef" for ch in sha):
        _fail("invalid_commit_sha", "repo.producer_commit")
    return sha


def resolve_contract_manifest_sha256(repo_root: Path = _REPO_ROOT) -> str:
    """Return SHA-256 of the v1 ``MANIFEST.sha256`` contract manifest."""
    raw = _read_regular_bytes(
        repo_root / _CONTRACT_MANIFEST_REL,
        "contract.manifest",
    )
    return hashlib.sha256(raw).hexdigest()


def _parse_args(argv: list[str] | None, runtime: _BotRuntime) -> _PilotArgs:
    parser = _SafeArgumentParser(
        prog="c5_pilot",
        description="Run the offline single-turn 2-arm C5 synthetic pilot.",
    )
    parser.add_argument("run_dir", help="Handoff directory with projection.")
    parser.add_argument("--cutoff-ts", default=DEFAULT_CUTOFF_TS)
    parser.add_argument("--exported-ts", default=DEFAULT_EXPORTED_TS)
    ns = parser.parse_args(argv)
    raw_dir = ns.run_dir
    if not isinstance(raw_dir, str) or not raw_dir or "\x00" in raw_dir:
        _fail("invalid_path", "run_dir")
    return _PilotArgs(
        run_dir=Path(raw_dir),
        cutoff_ts=runtime.rec.require_token(
            ns.cutoff_ts, "ts", "cli.cutoff_ts"
        ),
        exported_ts=runtime.rec.require_token(
            ns.exported_ts, "ts", "cli.exported_ts"
        ),
    )


def _require_env_path(var_name: str, missing_code: str) -> Path:
    raw = os.environ.get(var_name, "")
    err_path = f"env.{var_name}"
    if not raw or not raw.strip() or "\x00" in raw:
        _fail(missing_code, err_path)
    path = Path(raw)
    _reject_symlinks(path, err_path)
    return path


def _resolve_run_dir(run_dir: Path) -> Path:
    _reject_symlinks(run_dir, "run_dir")
    mode = _safe_stat_mode(run_dir, "run_dir")
    if mode is None or not stat.S_ISDIR(mode):
        _fail("invalid_path", "run_dir")
    return _safe_resolve(run_dir, strict=True, err_path="run_dir")


def _validate_run_dir_contents(run_dir: Path) -> None:
    if _safe_list_dir(run_dir, "run_dir") != _EXPECTED_RUN_ENTRIES:
        _fail("invalid_run_dir_contents", "run_dir")


def _validate_trust_path(run_resolved: Path) -> Path:
    err_path = f"env.{_TRUST_ENV_VAR}"
    trust_path = _require_env_path(_TRUST_ENV_VAR, "missing_trust_env")
    mode = _safe_stat_mode(trust_path, err_path)
    if mode is None:
        _fail("missing_trust_file", err_path)
    if not stat.S_ISREG(mode):
        _fail("invalid_path", err_path)
    trust_resolved = _safe_resolve(trust_path, strict=True, err_path=err_path)
    if trust_resolved == run_resolved or trust_resolved.is_relative_to(
        run_resolved
    ):
        _fail("trust_inside_run_dir", err_path)
    return trust_path


def _validate_witness_dir(run_resolved: Path) -> Path:
    err_path = f"env.{_WITNESS_ENV_VAR}"
    witness_dir = _require_env_path(_WITNESS_ENV_VAR, "missing_witness_env")
    witness_resolved = _safe_resolve(
        witness_dir, strict=False, err_path=err_path
    )
    if (
        witness_resolved == run_resolved
        or witness_resolved.is_relative_to(run_resolved)
        or run_resolved.is_relative_to(witness_resolved)
    ):
        _fail("witness_inside_run_dir", err_path)
    mode = _safe_stat_mode(witness_dir, err_path)
    if mode is not None:
        if not stat.S_ISDIR(mode):
            _fail("invalid_path", err_path)
        if _safe_list_dir(witness_dir, err_path):
            _fail("witness_dir_not_empty", err_path)
    else:
        for ancestor in witness_dir.parents:
            anc_mode = _safe_stat_mode(ancestor, err_path)
            if anc_mode is not None:
                if not stat.S_ISDIR(anc_mode):
                    _fail("invalid_path", err_path)
                break
    return witness_dir


def _resolve_pilot_prompt(req: Row) -> str:
    return (
        f"Offline synthetic pilot query {req['question_id']} "
        f"[{PILOT_PROMPT_CANARY}]"
    )


def _pilot_usage(completion_tokens: int, duration_ms: int) -> dict[str, Any]:
    return {
        "tool_attempts_charged": 0,
        "tool_attempts_pending": 0,
        "model_calls": 1,
        "prompt_tokens": 12,
        "completion_tokens": completion_tokens,
        "cost_usd": 0.001,
        "duration_ms": duration_ms,
        "has_unknown_usage": False,
    }


async def _pilot_chat_executor(cell_input: Row, context: RunContext) -> Row:
    if context.observation_mode != "synthetic":
        _fail("forbidden_override", "context.observation_mode")
    req_cfg = str(cell_input["arm"]["requested_config"])
    base: dict[str, Any] = {
        "call_category": "model",
        "counts_against_tool_budget": False,
        "dispatch_confirmation": "confirmed_sent",
        "seed_verification": "unverified",
    }
    if req_cfg == "cfg-pilot-chat-a-v1":
        return _freeze_local(
            {
                **base,
                "outcome": "succeeded",
                "output_text": "Synthetic rice answer for arm-a.",
                "reported_model": "phyto-model-a",
                "usage": _pilot_usage(completion_tokens=8, duration_ms=25),
            }
        )
    if req_cfg == "cfg-pilot-chat-b-v1":
        return _freeze_local(
            {
                **base,
                "outcome": "failed",
                "error_code": "synthetic_arm_b_failure",
                "reported_model": None,
                "output_text": None,
                "usage": _pilot_usage(completion_tokens=0, duration_ms=15),
            }
        )
    _fail("unknown_profile", "cell.arm.requested_config")


def _prepare_session(
    argv: list[str] | None,
    runtime: _BotRuntime,
    *,
    now_ts: str | None = None,
) -> _PilotSession:
    args = _parse_args(argv, runtime)
    effective_now = (
        _format_utc_ms(datetime.now(UTC))
        if now_ts is None
        else runtime.rec.require_token(now_ts, "ts", "now_ts")
    )
    run_resolved = _resolve_run_dir(args.run_dir)
    trust_path = _validate_trust_path(run_resolved)
    witness_dir = _validate_witness_dir(run_resolved)
    _validate_run_dir_contents(args.run_dir)

    producer_commit = resolve_producer_commit(_REPO_ROOT)
    contract_sha = resolve_contract_manifest_sha256(_REPO_ROOT)

    proj_bytes = _read_regular_bytes(
        args.run_dir / "projection.json", "projection"
    )
    binding = _load_json_object(
        args.run_dir / "binding.json", "binding", runtime
    )
    trust = _load_json_object(trust_path, "trust", runtime)
    projection = runtime.exp.read_projection(
        proj_bytes,
        binding,
        trust,
        allowed_profiles=PILOT_ALLOWED_PROFILES,
        expected_shas={"producer_sha": producer_commit},
        now_ts=effective_now,
    )
    if trust["contract_version"] != int(runtime.cfg.SCHEMA_VERSION):
        _fail("invalid_contract_version", "trust.contract_version")
    if trust["allowed_scope"] != "offline_synthetic":
        _fail("disallowed_scope", "trust.allowed_scope")
    return _PilotSession(
        args=args,
        witness_dir=witness_dir,
        producer_commit=producer_commit,
        contract_sha=contract_sha,
        observation_id=str(binding["observation_id"]),
        projection=projection,
    )


def _execute_and_seal(session: _PilotSession, runtime: _BotRuntime) -> None:
    projection = session.projection
    witness_ref = runtime.rec.derive_scoped_id(
        "wit", str(projection["batch_id"])
    )
    witness = PilotWitnessSink(session.witness_dir, witness_ref=witness_ref)
    context = runtime.exp.RunContext(
        projection=projection,
        executor=_pilot_chat_executor,
        recorder=runtime.exp.Recorder(),
        clock=_make_pilot_clock(_CLOCK_START_UTC),
        allowed_profiles=PILOT_ALLOWED_PROFILES,
        observation_mode="synthetic",
        producer_id=PILOT_PRODUCER_ID,
        witness=witness,
        prompt_resolver=_resolve_pilot_prompt,
    )
    snapshot = asyncio.run(runtime.exp.run_projection(projection, context))
    receipt = witness.close_boundary(
        _freeze_local(
            {
                "experiment_id": projection["experiment_id"],
                "batch_id": projection["batch_id"],
                "observation_id": session.observation_id,
                "cutoff_ts": session.args.cutoff_ts,
            }
        )
    )
    registration = runtime.exp.seal_batch(
        snapshot,
        session.args.run_dir / "batch",
        witness_ref=str(receipt["witness_ref"]),
        witness_manifest_sha256=str(receipt["witness_manifest_sha256"]),
        contract_manifest_sha256=session.contract_sha,
        producer_commit=session.producer_commit,
        observation_id=session.observation_id,
        cutoff_ts=session.args.cutoff_ts,
        exported_ts=session.args.exported_ts,
    )
    reg_bytes = (
        runtime.rec.encode_canonical_json(
            _thaw_local(registration), "registration"
        )
        + b"\n"
    )
    _atomic_write_bytes(
        session.args.run_dir / "registration.json", reg_bytes, "registration"
    )


def run_pilot(
    argv: list[str] | None = None,
    *,
    now_ts: str | None = None,
) -> None:
    """Validate, execute, witness, and seal one offline synthetic C5 pilot."""
    if os.environ.get(_TESTING_ENV_VAR) != "1":
        _fail("testing_isolation_required", f"env.{_TESTING_ENV_VAR}")
    runtime = _load_runtime()
    try:
        session = _prepare_session(argv, runtime, now_ts=now_ts)
        _execute_and_seal(session, runtime)
    except _PilotError as exc:
        raise runtime.experiment_error(exc.code, exc.path) from None


def main(argv: list[str] | None = None) -> int:
    """Run the offline C5 pilot CLI and return 0 on success or 2 on error."""
    if os.environ.get(_TESTING_ENV_VAR) != "1":
        sys.stderr.write(
            f"testing_isolation_required at env.{_TESTING_ENV_VAR}\n"
        )
        return 2
    runtime = _load_runtime()
    try:
        session = _prepare_session(argv, runtime)
        _execute_and_seal(session, runtime)
    except (_PilotError, runtime.experiment_error) as exc:
        sys.stderr.write(f"{exc.code} at {exc.path}\n")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
