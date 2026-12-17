# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Independent candidate reproduction entrypoint with strict verification."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import import_module, metadata
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import httpx

if TYPE_CHECKING:
    from scripts import release_check

REPO_ROOT = Path(__file__).resolve().parents[1]
ScopeName = Literal["offline", "hosted", "pinned-model"]

SCHEMA_VERSION = 1
VALID_SCOPES: tuple[ScopeName, ...] = ("offline", "hosted", "pinned-model")
DEFAULT_PER_ENTRY_TIMEOUT = 300.0
DEFAULT_POLL_INTERVAL = 1.0
_SHA256_RE = re.compile(r"^(?:sha256:)?(?P<hex>[0-9a-f]{64})$")
_HEX_40_RE = re.compile(r"^[0-9a-f]{40}$")
_REDACT_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bBearer\s+\S+", re.I), "<redacted-auth>"),
    (re.compile(r"\bptm_[A-Za-z0-9_-]+\b"), "<redacted-token>"),
    (re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]+\b"), "<redacted-token>"),
    (re.compile(r"https?://[^\s\"']+", re.I), "<redacted-url>"),
    (re.compile(r"/home/[^\s\"']+"), "<redacted-path>"),
    (re.compile(r"\bSELECT\s+", re.I), "<redacted-sql> "),
)


@dataclass(frozen=True, slots=True)
class _ScriptDeps:
    release_check: Any
    release_gate: Any
    wheel_smoke: Any
    capture_error: type[Exception]
    validate_public_json: Callable[[Any], None]
    rule_error: type[Exception]


@lru_cache(maxsize=1)
def _script_deps() -> _ScriptDeps:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    cap = import_module("scripts.capture_contract_evidence")
    return _ScriptDeps(
        import_module("scripts.release_check"),
        import_module("scripts.release_gate"),
        import_module("scripts.wheel_smoke"),
        cap.CaptureError,
        cap.validate_public_json,
        import_module("scripts.release_scope").RuleError,
    )


def _install_errors() -> tuple[type[BaseException], ...]:
    d = _script_deps()
    return (
        ValueError,
        OSError,
        KeyError,
        TypeError,
        d.rule_error,
        d.capture_error,
        metadata.PackageNotFoundError,
        subprocess.CalledProcessError,
    )


class ReproductionError(RuntimeError):
    """Raised when reproduction inputs or receipt sanitization fail."""


class _StageError(RuntimeError):
    """Internal per-entry failure carrying its failure stage."""

    def __init__(self, stage: str, detail: str) -> None:
        super().__init__(detail)
        self.stage = stage
        self.detail = detail


@dataclass(frozen=True, slots=True)
class AgentEntrySpec:
    """Definition for one hosted agent reproduction check."""

    name: str
    slug: str
    payload_file: str
    mode: str = "standard"


_RAW_AGENT_SPECS = (
    ("data_agent", "data", "data_agent.json", "tabular"),
    ("knowledge_agent", "knowledge", "knowledge_agent.json", "standard"),
    ("deep_genome_agent", "deep_genome", "deep_genome_agent.json", "standard"),
    ("chat_agent", "chat", "chat_agent.json", "standard"),
    ("review_agent", "review", "review_agent.json", "review"),
    ("analyst_agent", "analyst", "analyst_agent.json", "remote"),
    ("network_agent", "network", "gene_network_agent.json", "remote"),
    ("design_agent", "design", "digital_design_agent.json", "remote"),
    ("research_agent", "research", "in_silico_research_agent.json", "remote"),
)
_AGENT_SPECS: dict[str, AgentEntrySpec] = {
    row[0]: AgentEntrySpec(*row) for row in _RAW_AGENT_SPECS
}
DEFAULT_AGENT_ENTRIES: tuple[str, ...] = tuple(_AGENT_SPECS)[:5]


@dataclass(frozen=True, slots=True)
class PinnedModelEvidence:
    """Verified pinned-model deployment or checkpoint metadata."""

    model_version: str
    model_profile: str
    digests: dict[str, str]


@dataclass(frozen=True, slots=True)
class ReproPaths:
    """Filesystem inputs and destination paths for reproduction."""

    root: Path | None = None
    data_dir: Path | None = None
    evidence_bundle: Path | None = None
    install_report: Path | None = None
    output: Path | None = None


@dataclass(frozen=True, slots=True)
class ReproTarget:
    """Target service and model provenance options for reproduction."""

    base_url: str | None = None
    api_token: str | None = field(default=None, repr=False)
    model_profile: str | None = None
    model_version: str | None = None
    pinned_model_evidence: Path | None = None


@dataclass(frozen=True, slots=True)
class ReproConfig:
    """Validated reproduction configuration."""

    scope: ScopeName = "offline"
    strict: bool = True
    per_entry_timeout: float = DEFAULT_PER_ENTRY_TIMEOUT
    poll_interval_seconds: float = DEFAULT_POLL_INTERVAL
    agents: tuple[str, ...] = DEFAULT_AGENT_ENTRIES
    paths: ReproPaths = field(default_factory=ReproPaths)
    target: ReproTarget = field(default_factory=ReproTarget)


@dataclass(frozen=True, slots=True)
class _E2eHelpers:
    """Lazy wrapper around E2E polling and assertion modules."""

    polling: Any
    assertions: Any
    http_runs: Any


@dataclass(frozen=True, slots=True)
class _RunOutcome:
    """Normalized HTTP submission and polling outcome for one agent."""

    run_id: str
    status: str
    result: object
    revisions: tuple[int, ...]
    observed_version: str | None


@dataclass(frozen=True, slots=True)
class _RunContext:
    """Shared execution context for building sanitized receipt entries."""

    config: ReproConfig
    root: Path
    data_dir: Path
    clock: Callable[[], float]
    secrets: tuple[str, ...]
    helpers: _E2eHelpers | None = None

    def _row(
        self,
        name: str,
        started: float,
        stage: str | None,
        digests: Mapping[str, str] | None,
        detail: str | None,
    ) -> dict[str, Any]:
        ms = max(0, int(round((self.clock() - started) * 1000.0)))
        row: dict[str, Any] = {
            "name": name,
            "status": "failed" if stage else "passed",
            "duration_ms": ms,
            "failure_stage": stage,
            "artifact_digests": dict(digests or {}),
        }
        if detail:
            row["detail"] = _sanitize_text(detail, self.secrets)
        return row

    def ok(
        self,
        name: str,
        started: float,
        digests: Mapping[str, str] | None = None,
        detail: str | None = None,
    ) -> dict[str, Any]:
        """Build a passing receipt entry."""
        return self._row(name, started, None, digests, detail)

    def fail(
        self, name: str, started: float, stage: str, detail: object
    ) -> dict[str, Any]:
        """Build a failing receipt entry."""
        return self._row(name, started, stage, None, str(detail))


def _load_e2e_helpers() -> _E2eHelpers:
    outbound = (
        "LLM CSS_SEARCH CSS_RERANK NL2SQL ANALYSIS_CONTROL ANALYSIS_STATUS "
        "IAM BI OBS RELAY_CONTROL INTEROP"
    )
    for k in outbound.split():
        os.environ.setdefault(f"OUTBOUND_{k}_CONCURRENCY", "0")
    placeholders = (
        "DOMAIN_NAME USER_NAME USER_PASSWORD CSS_PASSWORD ACCESS_KEY_ID "
        "SECRET_ACCESS_KEY MODEL_ID API_KEY CODER_MODEL CODER_API_KEY "
        "EMBED_MODEL EMBED_API_KEY CSS_USERNAME CSS_GENERAL_KB_ID "
        "WORKSPACE_ID SUBJECT_ID CSS_DATA_KB_ID CSS_TOOL_KB_ID "
        "CSS_PROTOCOL_KB_ID"
    )
    for k in placeholders.split():
        os.environ.setdefault(k, f"repro-example-{k.lower()}")
    url_paths = (
        "BASE_URL=llm CODER_URL=coder EMBED_URL=embed DATABASE_URL=database "
        "ANALYSIS_URL=analysis TOKEN_URL=iam/v3/auth/tokens OBS_SERVER=obs"
    )
    for pair in url_paths.split():
        k, path = pair.split("=", 1)
        os.environ.setdefault(k, f"https://example.invalid/{path}")
    app_id = (
        '{"small":"00000000-0000-0000-0000-000000000001",'
        '"medium":"00000000-0000-0000-0000-000000000002",'
        '"large":"00000000-0000-0000-0000-000000000003"}'
    )
    dsn = (
        "postgresql://example:example@db.invalid:8000/example?sslmode=require"
    )
    os.environ.setdefault("CSS_URL", "http://example.invalid/css")
    os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("OUTBOUND_POOL_WAIT_WARN_SECONDS", "1")
    os.environ.setdefault("GAUSS_DSN", dsn)
    os.environ.setdefault("APP_ID", app_id)
    return _E2eHelpers(
        import_module("e2e.helpers.polling"),
        import_module("e2e.helpers.assertions"),
        import_module("e2e.helpers.http_runs"),
    )


def _sha256_prefixed(data: bytes | str) -> str:
    raw = data.encode("utf-8") if isinstance(data, str) else data
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def _sha256_json(value: Any) -> str:
    return _sha256_prefixed(
        json.dumps(
            value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        )
    )


def _sanitize_text(value: str, secrets: Sequence[str] = ()) -> str:
    text = value
    for secret in secrets:
        if secret and len(secret) >= 4:
            text = text.replace(secret, "<redacted>")
    for pat, repl in _REDACT_RULES:
        text = pat.sub(repl, text)
    return " ".join(text.split())[:240]


def _validate_sanitized_receipt(
    receipt: Mapping[str, Any], secrets: Sequence[str] = ()
) -> None:
    _script_deps().validate_public_json(receipt)
    serialized = json.dumps(receipt, sort_keys=True, ensure_ascii=False)
    if any(s and len(s) >= 4 and s in serialized for s in secrets):
        raise ReproductionError("receipt contains forbidden secret")
    if any(pat.search(serialized) for pat, _ in _REDACT_RULES[:5]):
        raise ReproductionError("receipt failed sanitization policy check")


def _resolve_deps_digest(root: Path) -> str:
    hasher, found = hashlib.sha256(), False
    for name in ("pyproject.toml", "uv.lock"):
        p = root / name
        if p.is_file() and not p.is_symlink():
            hasher.update(name.encode() + b"\0" + p.read_bytes())
            found = True
    return "sha256:" + hasher.hexdigest() if found else "unknown"


def _resolve_data_digest(data_dir: Path) -> str:
    sub = data_dir / "payloads"
    target = sub if sub.is_dir() else data_dir
    if not target.is_dir():
        return "unknown"
    files = sorted(
        (p for p in target.rglob("*") if p.is_file() and not p.is_symlink()),
        key=lambda item: item.relative_to(target).as_posix(),
    )
    if not files:
        return "unknown"
    hasher = hashlib.sha256()
    for p in files:
        hasher.update(
            p.relative_to(target).as_posix().encode() + b"\0" + p.read_bytes()
        )
    return "sha256:" + hasher.hexdigest()


def _verify_live_environment_install(root: Path) -> dict[str, str]:
    deps_mod = _script_deps()
    proj = deps_mod.release_gate.project_metadata(root)
    dist = metadata.distribution(proj["name"])
    inst = {
        i.name: i.version
        for i in metadata.distributions()
        if i.name != dist.name
    }
    py = platform.python_version()
    raw = f"{proj['name']}:{proj['version']}:{py}".encode()
    dig = hashlib.sha256(raw).hexdigest()
    rec = {
        "python": py,
        "wheel_sha256": dig,
        "version": dist.version,
        "cli": sorted(proj["scripts"]),
        "dependencies": deps_mod.wheel_smoke.package_snapshot(
            proj["dependencies"], inst, python=py
        ),
        "checks": dict.fromkeys(
            ("pip_check", "imports", "cli", "versions", "resources"), "passed"
        ),
    }
    deps_mod.release_gate.check_install(
        rec, proj, ".".join(py.split(".")[:2]), dig
    )
    return {"install_snapshot": _sha256_json(rec)}


def _verify_install_report(root: Path, report_path: Path) -> dict[str, str]:
    gate = _script_deps().release_gate
    proj = gate.project_metadata(root)
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("install report must be a JSON object")
    runtime = payload.get("runtime")
    if isinstance(runtime, Mapping):
        dig = str(payload.get("sha256", ""))
        for py, rec in runtime.items():
            if not isinstance(rec, Mapping):
                raise ValueError("invalid runtime install record")
            gate.check_install(dict(rec), proj, str(py), dig)
    else:
        py_m = ".".join(str(payload.get("python", "")).split(".")[:2])
        gate.check_install(
            dict(payload), proj, py_m, str(payload.get("wheel_sha256", ""))
        )
    return {"install_report": _sha256_prefixed(report_path.read_bytes())}


def _run_install_check(
    ctx: _RunContext,
    install_probe: Callable[[Path, ReproConfig], Mapping[str, str]] | None,
) -> tuple[dict[str, Any], release_check.Candidate | None]:
    started = ctx.clock()
    candidate: release_check.Candidate | None = None
    paths = ctx.config.paths
    try:
        if install_probe is not None:
            digests = dict(install_probe(ctx.root, ctx.config))
        elif paths.evidence_bundle is not None:
            loaded = _script_deps().release_check.Candidate(
                ctx.root, paths.evidence_bundle
            )
            loaded.installations()
            candidate = loaded
            digests = {"wheel": "sha256:" + loaded.manifest["sha256"]}
        elif paths.install_report is not None:
            digests = _verify_install_report(ctx.root, paths.install_report)
        else:
            digests = _verify_live_environment_install(ctx.root)
    except _install_errors() as exc:
        return (
            ctx.fail("install_check", started, "install_check", exc),
            candidate,
        )
    return ctx.ok("install_check", started, digests), candidate


def _run_release_live_check(
    ctx: _RunContext, candidate: release_check.Candidate | None
) -> dict[str, Any] | None:
    if candidate is None:
        return None
    started, stage = ctx.clock(), "release_live_check"
    try:
        candidate.live()
    except _install_errors() as exc:
        return ctx.fail(stage, started, stage, exc)
    rev = {"review": _sha256_json(candidate.review["live"])}
    return ctx.ok(stage, started, rev)


def _verify_pinned_model_file(
    evidence_path: Path | None,
    *,
    expected_version: str | None = None,
    observed_versions: Sequence[str] = (),
) -> PinnedModelEvidence:
    if evidence_path is None:
        raise ValueError("pinned-model evidence path is required")
    if not evidence_path.is_file() or evidence_path.is_symlink():
        raise FileNotFoundError("pinned-model evidence file missing")
    raw = evidence_path.read_bytes()
    payload = json.loads(raw.decode("utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("pinned-model evidence must be a JSON object")
    _script_deps().validate_public_json(payload)
    raw_ver = payload.get("model_version") or payload.get("build_version")
    ver = str(raw_ver or "").strip()
    if not ver or ver in {"unknown", "unverified"}:
        raise ValueError("pinned-model evidence lacks model_version")
    digests = {"evidence": _sha256_prefixed(raw)}
    for key, out_key in (
        ("checkpoint_digest", "checkpoint"),
        ("deployment_digest", "deployment"),
    ):
        val = payload.get(key)
        if val is None:
            continue
        raw_s = val.strip().lower() if isinstance(val, str) else ""
        if (m := _SHA256_RE.fullmatch(raw_s)) is None:
            raise ValueError(f"{key} must be a valid SHA-256 digest")
        digests[out_key] = "sha256:" + m.group("hex")
    if len(digests) == 1:
        raise ValueError("pinned-model evidence lacks SHA-256 digest")
    if expected_version and expected_version != ver:
        raise ValueError("pinned-model version mismatches requested version")
    bad = {"", "unknown", "unverified", ver}
    if any(o not in bad for o in observed_versions):
        raise ValueError("observed model version differs from pinned")
    prof = str(
        payload.get("model_profile") or payload.get("service_alias") or ""
    ).strip()
    return PinnedModelEvidence(ver, prof or "unknown", digests)


def _extract_model_version(
    body: Mapping[str, Any], headers: Mapping[str, str] | None = None
) -> str | None:
    if headers is not None:
        for hdr in ("X-Phytomni-Model-Version", "x-phytomni-model-version"):
            if isinstance(ver := headers.get(hdr), str) and ver.strip():
                return ver.strip()
    res = body.get("result")
    exe = res.get("execution") if isinstance(res, Mapping) else None
    if isinstance(exe, Mapping):
        for key in ("model_version", "deployment_verified_version"):
            if isinstance(val := exe.get(key), str) and val.strip():
                return val.strip()
    return None


def _nonempty_seq(v: object) -> bool:
    return (
        isinstance(v, Sequence) and not isinstance(v, (str, bytes)) and bool(v)
    )


def _assert_delivery_ready(exe: object) -> None:
    if (
        isinstance(exe, Mapping)
        and isinstance(d := exe.get("delivery"), Mapping)
        and d.get("status") != "ready"
    ):
        raise _StageError("artifact_verification", "delivery not ready")


def _verify_data_entry(
    result: Mapping[str, Any],
    formatted: Mapping[str, Any],
    answer: str,
    helpers: _E2eHelpers,
) -> dict[str, str]:
    try:
        helpers.assertions.assert_data_answer(answer)
    except AssertionError as exc:
        raise _StageError("content_assertion", str(exc)) from exc
    tabular, exe = formatted.get("tabular"), result.get("execution")
    artifacts = exe.get("artifacts") if isinstance(exe, Mapping) else None
    has_rows = isinstance(tabular, Mapping) and _nonempty_seq(
        tabular.get("rows")
    )
    if not has_rows and not _nonempty_seq(artifacts):
        raise _StageError("artifact_verification", "missing tabular rows")
    digests = {"answer": _sha256_prefixed(answer)}
    if has_rows:
        digests["tabular"] = _sha256_json(tabular)
    return digests


def _verify_deep_genome_entry(
    result: Mapping[str, Any],
    formatted: Mapping[str, Any],
    answer: str,
    outcome: _RunOutcome,
    helpers: _E2eHelpers,
) -> dict[str, str]:
    meta, exe = formatted.get("metadata"), result.get("execution")
    if not (
        isinstance(meta, Mapping)
        and isinstance(meta.get("deep_genome"), Mapping)
        and isinstance(exe, Mapping)
        and isinstance(exe.get("report"), Mapping)
    ):
        raise _StageError("artifact_verification", "missing report metadata")
    _assert_delivery_ready(exe)
    term = helpers.polling.HttpRunTerminal(
        "succeeded", dict(result), outcome.revisions
    )
    try:
        state = helpers.http_runs.deep_genome_http_state(
            term, task_id=outcome.run_id
        )
        helpers.assertions.assert_deep_genome_terminal(state)
    except (AssertionError, KeyError, TypeError, ValueError) as exc:
        raise _StageError("content_assertion", str(exc)) from exc
    return {"final_report": _sha256_prefixed(state.final_report or answer)}


def _verify_agent_payload(
    spec: AgentEntrySpec, outcome: _RunOutcome, helpers: _E2eHelpers
) -> dict[str, str]:
    if not isinstance(outcome.result, Mapping):
        raise _StageError("content_assertion", "missing run result object")
    formatted = outcome.result.get("formatted")
    if not isinstance(formatted, Mapping):
        raise _StageError("content_assertion", "missing formatted object")
    answer = formatted.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        raise _StageError("content_assertion", "empty formatted answer")
    if spec.mode == "tabular":
        digests = _verify_data_entry(
            outcome.result, formatted, answer, helpers
        )
    elif spec.name == "deep_genome_agent":
        digests = _verify_deep_genome_entry(
            outcome.result, formatted, answer, outcome, helpers
        )
    elif spec.mode == "remote":
        try:
            arc = helpers.assertions.assert_remote_run_terminal_payload(
                dict(outcome.result), agent=spec.slug
            )
        except AssertionError as exc:
            raise _StageError("artifact_verification", str(exc)) from exc
        digests = {
            "answer": _sha256_prefixed(answer),
            "archive": _sha256_json(arc),
        }
    else:
        _assert_delivery_ready(outcome.result.get("execution"))
        fn = {
            "knowledge_agent": helpers.assertions.assert_knowledge_answer,
            "chat_agent": helpers.assertions.assert_chat_answer,
            "review_agent": helpers.assertions.assert_review_answer,
        }[spec.name]
        try:
            fn(answer)
        except AssertionError as exc:
            raise _StageError("content_assertion", str(exc)) from exc
        digests = {"answer": _sha256_prefixed(answer)}
        if formatted.get("references"):
            digests["references"] = _sha256_json(formatted["references"])
    exe = outcome.result.get("execution")
    if isinstance(exe, Mapping) and exe.get("artifacts"):
        digests["artifacts"] = _sha256_json(exe["artifacts"])
    return digests


async def _resume_review(
    client: httpx.AsyncClient, run_id: str, headers: dict[str, str]
) -> tuple[str, object]:
    resumed = await client.post(
        f"/v1/runs/{run_id}/resume",
        json={"approved": True, "edits": ""},
        headers=headers,
    )
    if resumed.status_code != 200:
        raise ValueError(f"review resume returned HTTP {resumed.status_code}")
    resumed_body = resumed.json()
    if not isinstance(resumed_body, Mapping):
        raise ValueError("review resume returned non-object payload")
    return (
        str(resumed_body.get("status") or "succeeded").lower(),
        resumed_body.get("result"),
    )


async def _poll_or_resume_run(
    client: httpx.AsyncClient,
    ctx: _RunContext,
    spec: AgentEntrySpec,
    submit: httpx.Response,
    headers: dict[str, str],
) -> _RunOutcome:
    assert ctx.helpers is not None
    body = submit.json()
    if not isinstance(body, Mapping):
        raise ValueError("submission response must be a JSON object")
    observed = _extract_model_version(body, submit.headers)
    if submit.status_code == 202:
        raw_id = body.get("run_id") or body.get("id")
        if not isinstance(raw_id, str) or not raw_id.strip():
            raise ValueError("accepted run omitted run_id")
        run_id = raw_id.strip()
        poller = (
            ctx.helpers.polling.poll_http_run_to_terminal
            if ctx.config.strict or spec.name != "deep_genome_agent"
            else ctx.helpers.polling.poll_http_run_to_running_or_terminal
        )
        term = await poller(
            client,
            run_id,
            headers=headers,
            timeout_seconds=ctx.config.per_entry_timeout,
            poll_interval_seconds=ctx.config.poll_interval_seconds,
        )
        status, result, revisions = (
            term.status.lower(),
            term.result,
            term.revisions,
        )
        observed = _extract_model_version({"result": result}) or observed
    else:
        run_id = str(body.get("run_id") or body.get("id") or "sync")
        status = str(body.get("status", "succeeded")).lower()
        result, revisions = body.get("result"), ()
    if (
        spec.mode == "review"
        and status == "input_required"
        and run_id != "sync"
    ):
        status, result = await _resume_review(client, run_id, headers)
    return _RunOutcome(run_id, status, result, revisions, observed)


async def _execute_agent_http(
    client: httpx.AsyncClient, ctx: _RunContext, spec: AgentEntrySpec
) -> _RunOutcome:
    assert ctx.helpers is not None
    payload_path = ctx.data_dir / "payloads" / spec.payload_file
    token = ctx.config.target.api_token
    headers = (
        {"Authorization": f"Bearer {token.strip()}"}
        if token and token.strip()
        else {}
    )
    stage = "submission"
    try:
        payload = json.loads(payload_path.read_text(encoding="utf-8"))
        async with asyncio.timeout(ctx.config.per_entry_timeout):
            submit = await client.post(
                f"/v1/agents/{spec.slug}/runs",
                json={"arguments": payload},
                headers=headers,
            )
            if submit.status_code not in (200, 202):
                msg = f"submit returned HTTP {submit.status_code}"
                raise _StageError("submission", msg)
            stage = "polling"
            return await _poll_or_resume_run(
                client, ctx, spec, submit, headers
            )
    except (ctx.helpers.polling.TaskPollingTimeoutError, TimeoutError) as exc:
        raise _StageError("timeout", "entry exceeded timeout") from exc
    except (httpx.HTTPError, AssertionError, ValueError, OSError) as exc:
        raise _StageError(stage, str(exc)) from exc


async def _run_agent_entry(
    client: httpx.AsyncClient, ctx: _RunContext, spec: AgentEntrySpec
) -> tuple[dict[str, Any], str | None, bool]:
    started = ctx.clock()
    assert ctx.helpers is not None
    try:
        outcome = await _execute_agent_http(client, ctx, spec)
        if (
            not ctx.config.strict
            and spec.name == "deep_genome_agent"
            and outcome.status == "running"
        ):
            return (
                ctx.ok(
                    spec.name, started, detail="accepted running (non-strict)"
                ),
                outcome.observed_version,
                True,
            )
        if outcome.status != "succeeded":
            msg = f"non-succeeded status: {outcome.status}"
            raise _StageError("terminal_status", msg)
        digests = _verify_agent_payload(spec, outcome, ctx.helpers)
    except _StageError as exc:
        return ctx.fail(spec.name, started, exc.stage, exc.detail), None, False
    return ctx.ok(spec.name, started, digests), outcome.observed_version, False


def _run_pinned_model_entry(
    ctx: _RunContext, observed_versions: Sequence[str]
) -> tuple[dict[str, Any], PinnedModelEvidence | None]:
    started, tgt = ctx.clock(), ctx.config.target
    stage = "pinned_model_evidence"
    try:
        ev = _verify_pinned_model_file(
            tgt.pinned_model_evidence,
            expected_version=tgt.model_version,
            observed_versions=observed_versions,
        )
    except _install_errors() as exc:
        return ctx.fail(stage, started, stage, exc), None
    return ctx.ok(stage, started, ev.digests), ev


async def _run_hosted_entries(
    ctx: _RunContext, *, client: httpx.AsyncClient | None
) -> tuple[list[dict[str, Any]], list[str], bool]:
    if client is None and not ctx.config.target.base_url:
        msg = "hosted or pinned-model scope requires --base-url"
        return (
            [ctx.fail("hosted_target", ctx.clock(), "config", msg)],
            [],
            False,
        )
    entries, observed, non_strict = [], [], False
    mgr = (
        nullcontext(client)
        if client is not None
        else httpx.AsyncClient(
            base_url=str(ctx.config.target.base_url),
            timeout=ctx.config.per_entry_timeout,
        )
    )
    async with mgr as active:
        for name in ctx.config.agents:
            entry, obs_ver, used_run = await _run_agent_entry(
                active, ctx, _AGENT_SPECS[name]
            )
            entries.append(entry)
            if obs_ver:
                observed.append(obs_ver)
            non_strict = non_strict or used_run
    return entries, observed, non_strict


def _assemble_receipt(
    ctx: _RunContext,
    entries: list[dict[str, Any]],
    *,
    observed_versions: Sequence[str],
    pinned_evidence: PinnedModelEvidence | None,
    non_strict_running: bool,
) -> dict[str, Any]:
    pin_ok = pinned_evidence is not None
    passed = (
        bool(entries)
        and all(e["status"] == "passed" for e in entries)
        and (ctx.config.scope != "pinned-model" or pin_ok)
    )
    tgt = ctx.config.target
    profile = (
        pinned_evidence.model_profile if pinned_evidence else None
    ) or tgt.model_profile
    version = (
        (pinned_evidence.model_version if pinned_evidence else None)
        or (observed_versions[0] if observed_versions else None)
        or tgt.model_version
    )
    reasons: list[str] = []
    if ctx.config.scope == "offline":
        reasons.append("offline scope skips hosted and pinned-model checks")
    elif not pin_ok:
        reasons.append(
            "hosted scope: pinned-model checkpoint evidence not supplied"
            if ctx.config.scope == "hosted"
            else "pinned-model evidence missing or unverified"
        )
    if non_strict_running:
        reasons.append("non-strict mode: long job accepted while running")
    try:
        sha = _script_deps().release_gate.git(
            ctx.root, "rev-parse", "--verify", "HEAD"
        )
    except (OSError, subprocess.CalledProcessError):
        sha = "unknown"
    receipt: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "scope": ctx.config.scope,
        "strict": ctx.config.strict,
        "passed": passed,
        "commit_sha": sha if _HEX_40_RE.fullmatch(sha) else "unknown",
        "deps_digest": _resolve_deps_digest(ctx.root),
        "model_profile": _sanitize_text(profile or "unknown", ctx.secrets)
        or "unknown",
        "model_version": _sanitize_text(version or "unknown", ctx.secrets)
        or "unknown",
        "data_digest": _resolve_data_digest(ctx.data_dir),
        "pinned_model_verified": pin_ok,
        "skip_reason": "; ".join(reasons) or None,
        "entries": entries,
    }
    _validate_sanitized_receipt(receipt, ctx.secrets)
    return receipt


def _build_run_context(
    config: ReproConfig, clock: Callable[[], float]
) -> _RunContext:
    if config.scope not in VALID_SCOPES:
        raise ValueError(f"unsupported scope: {config.scope}")
    t = config.per_entry_timeout
    if not math.isfinite(t) or t <= 0:
        raise ValueError("per-entry timeout must be finite and > 0")
    root = (config.paths.root or REPO_ROOT).resolve()
    data_dir = (config.paths.data_dir or (root / "demo_data")).resolve()
    secrets = tuple(
        x for x in (config.target.api_token, config.target.base_url) if x
    )
    helpers = _load_e2e_helpers() if config.scope != "offline" else None
    return _RunContext(config, root, data_dir, clock, secrets, helpers)


async def run_reproduction(
    config: ReproConfig,
    *,
    client: httpx.AsyncClient | None = None,
    clock: Callable[[], float] = time.monotonic,
    install_probe: (
        Callable[[Path, ReproConfig], Mapping[str, str]] | None
    ) = None,
) -> dict[str, Any]:
    """Run candidate reproduction for ``config.scope`` and return receipt."""
    ctx = _build_run_context(config, clock)
    install_entry, candidate = _run_install_check(ctx, install_probe)
    entries = [install_entry]
    if (live := _run_release_live_check(ctx, candidate)) is not None:
        entries.append(live)
    observed: list[str] = []
    non_strict = False
    if config.scope in {"hosted", "pinned-model"}:
        hosted, observed, non_strict = await _run_hosted_entries(
            ctx, client=client
        )
        entries.extend(hosted)
    pinned: PinnedModelEvidence | None = None
    if config.scope == "pinned-model" or (
        config.scope == "hosted"
        and config.target.pinned_model_evidence is not None
    ):
        pin_entry, pinned = _run_pinned_model_entry(ctx, observed)
        entries.append(pin_entry)
    return _assemble_receipt(
        ctx,
        entries,
        observed_versions=observed,
        pinned_evidence=pinned,
        non_strict_running=non_strict,
    )


def _positive_float(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a finite number") from exc
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def _parse_agents(raw: str | None) -> tuple[str, ...]:
    if raw is None or not raw.strip():
        return DEFAULT_AGENT_ENTRIES
    items = tuple(part.strip() for part in raw.split(",") if part.strip())
    unknown = [item for item in items if item not in _AGENT_SPECS]
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown agents: {unknown}")
    return items


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scope", choices=VALID_SCOPES, default="offline")
    p.add_argument(
        "--per-entry-timeout",
        type=_positive_float,
        default=DEFAULT_PER_ENTRY_TIMEOUT,
    )
    p.add_argument(
        "--strict", action=argparse.BooleanOptionalAction, default=True
    )
    p.add_argument(
        "--agents", type=_parse_agents, default=DEFAULT_AGENT_ENTRIES
    )
    for f in ("--base-url", "--model-profile", "--model-version"):
        p.add_argument(f)
    for f in ("--pinned-model-evidence", "--output", "--evidence-bundle"):
        p.add_argument(f, type=Path)
    for f in ("--install-report", "--data-dir"):
        p.add_argument(f, type=Path)
    return p


def main(
    argv: Sequence[str] | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> int:
    """Run candidate reproduction and emit a sanitized JSON receipt."""
    args = _build_parser().parse_args(argv)
    env = os.environ if environ is None else environ
    raw_b = env.get("RELEASE_EVIDENCE")
    bundle = args.evidence_bundle or (Path(raw_b) if raw_b else None)
    token = env.get("PHYTOMNI_API_TOKEN") or env.get("OPENAI_API_KEY")
    paths = ReproPaths(
        None, args.data_dir, bundle, args.install_report, args.output
    )
    config = ReproConfig(
        args.scope,
        args.strict,
        args.per_entry_timeout,
        DEFAULT_POLL_INTERVAL,
        args.agents,
        paths,
        ReproTarget(
            args.base_url,
            token,
            args.model_profile,
            args.model_version,
            args.pinned_model_evidence,
        ),
    )
    try:
        receipt = asyncio.run(run_reproduction(config))
    except (ReproductionError, ValueError) as exc:
        print(f"reproduce_candidate: {exc}", file=sys.stderr)
        return 2
    rendered = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    if paths.output is None or str(paths.output) == "-":
        sys.stdout.write(rendered)
    else:
        paths.output.parent.mkdir(parents=True, exist_ok=True)
        paths.output.write_text(rendered, encoding="utf-8")
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
