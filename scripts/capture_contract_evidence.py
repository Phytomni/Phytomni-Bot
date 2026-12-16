# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
"""Capture a sanitized, current-SHA Bot contract evidence packet."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scripts.ci_evidence import (
    SUPPORTED_PYTHON,
    CaptureError,
    parse_python_matrix,
    validate_ci,
)
from scripts.evidence_packet import (
    hash_lines,
    new_packet,
    read_members,
    write_members,
)

_ROOT = Path(__file__).resolve().parents[1]
_SHA_PATTERN = re.compile(r"\bbot_sha=(\S*)")
_EXIT_PATTERN = re.compile(r"\bexit_code=(\S*)")
_SHA_VALUE = re.compile(r"^[0-9a-f]{40}$")
_FORBIDDEN_TEXT = (
    "Bearer ",
    "/home/",
    "SELECT ",
    "PROVIDER-PAYLOAD",
    "PRIVATE_RESULT",
)
A2UI_FIXTURES = (
    "docs/contracts/a2ui/chat_confirm/downlink.json",
    "docs/contracts/a2ui/chat_form/downlink.json",
    "docs/contracts/a2ui/chat_choice/downlink.json",
    "docs/contracts/a2ui/chat_confirm/success_accept.json",
    "docs/contracts/a2ui/chat_form/success_submit.json",
    "docs/contracts/a2ui/chat_form/success_cancel.json",
    "docs/contracts/a2ui/chat_choice/success_submit.json",
    "docs/contracts/a2ui/chat_choice/success_cancel.json",
    "docs/contracts/a2ui/multi_turn/round2_downlink.json",
)
HTTP_GOLDENS = (
    "docs/contracts/http/chat_terminal_succeeded.json",
    "docs/contracts/http/analyst_terminal_succeeded.json",
    "docs/contracts/http/review_terminal_succeeded.json",
    "docs/contracts/http/review_round2_input_required.json",
    "docs/contracts/http/error_400_run_widget_payload_mismatch.json",
    "docs/contracts/http/error_404_owner_safe_not_found.json",
    "docs/contracts/http/error_409_already_handled.json",
    "docs/contracts/http/error_422_capability_validation.json",
    "docs/contracts/http/a2ui_request_64k_exact.json",
    "docs/contracts/http/a2ui_request_64k_plus_one.json",
    "docs/contracts/http/a2ui_response_1m_exact.json",
    "docs/contracts/http/a2ui_response_1m_plus_one.json",
    "docs/contracts/http/streamed_run_accumulated_answer.json",
    "docs/contracts/http/deep_genome_bounded_reports.json",
    "docs/contracts/http/dataagent_incident_replay_guarded.json",
    "docs/contracts/http/expert_local_edge_contract.json",
    "docs/contracts/http/remote_partial_acceptance.json",
    "docs/contracts/http/remote_registry_degraded.json",
)

__all__ = [
    "A2UI_FIXTURES",
    "AcceptanceEvidence",
    "ArtifactInputs",
    "CaptureError",
    "CaptureOptions",
    "Checkout",
    "ContractHashes",
    "GateEvidence",
    "HTTP_GOLDENS",
    "SUPPORTED_PYTHON",
    "capture_evidence",
    "checkout",
    "ensure_output_root",
    "json_object",
    "load_ci",
    "load_gate",
    "main",
    "parse_gate_log",
    "parse_python_matrix",
    "validate_public_json",
    "verify_packet",
    "write_artifact",
]


@dataclass(frozen=True, slots=True)
class ContractHashes:
    """Hashes for the two tracked public contract asset sets."""

    fixture_sha256: dict[str, str]
    http_body_sha256: dict[str, str]


@dataclass(frozen=True, slots=True)
class GateEvidence:
    """Exit results for focused, full, and supported-version gates."""

    focused_exit_code: int
    full_gate_exit_code: int
    python_matrix: dict[str, str]


@dataclass(frozen=True, slots=True)
class AcceptanceEvidence:
    """Public manifest fields for one current-SHA evidence packet."""

    source: Checkout
    ci_execution_id: str
    hashes: ContractHashes
    gates: GateEvidence
    generated_at: str


@dataclass(frozen=True, slots=True)
class CaptureOptions:
    """Input files and output boundary for one capture invocation."""

    focused_log: Path
    full_gate_log: Path
    python_matrix: Path
    output_root: Path
    allow_explained_paths: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ArtifactInputs:
    """Sanitized text copied alongside the JSON manifest."""

    focused_log: str
    full_gate_log: str
    python_matrix: Mapping[str, Any]


def _validate_sha(value: str, *, label: str = "SHA") -> str:
    """Return a lower-case forty-character Git SHA or reject it."""
    if not _SHA_VALUE.fullmatch(value):
        raise CaptureError(f"{label} must be a full 40-character SHA")
    return value


def _validate_text(value: str, *, label: str) -> None:
    """Reject sensitive or private text before it enters the packet."""
    for forbidden in _FORBIDDEN_TEXT:
        if forbidden in value:
            raise CaptureError(f"{label} contains forbidden evidence text")


def validate_public_json(value: Any) -> None:
    """Validate a JSON body against the public evidence redaction boundary."""
    try:
        serialized = json.dumps(value, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError) as exc:
        raise CaptureError("evidence body is not JSON serializable") from exc
    _validate_text(serialized, label="JSON evidence")


def parse_gate_log(text: str, *, expected_sha: str | None = None) -> int:
    """Validate one log's exact SHA and explicit zero exit marker."""
    _validate_text(text, label="gate log")
    values = _SHA_PATTERN.findall(text)
    if len(values) != 1:
        raise CaptureError("gate log must contain exactly one bot_sha")
    observed_sha = _validate_sha(values[0], label="logged SHA")
    if expected_sha is not None and observed_sha != expected_sha:
        raise CaptureError("gate log SHA does not match current SHA")
    exits = _EXIT_PATTERN.findall(text)
    if len(exits) != 1:
        raise CaptureError("gate log must contain exactly one exit_code")
    if not re.fullmatch(r"-?[0-9]{1,10}", exits[0]):
        raise CaptureError("invalid gate exit code")
    exit_code = int(exits[0])
    if exit_code != 0:
        raise CaptureError(f"gate exit code is {exit_code}")
    return exit_code


def ensure_output_root(repository: Path, output_root: Path) -> Path:
    """Require an evidence destination outside the repository."""
    repository_path = repository.resolve()
    output_path = output_root.expanduser().resolve()
    if (
        output_path == repository_path
        or repository_path in output_path.parents
    ):
        raise CaptureError("evidence output must be outside the repository")
    return output_path


def _run_git(repository: Path, *args: str) -> str:
    """Run one read-only Git query and return stdout."""
    try:
        completed = subprocess.run(
            ["git", "--no-replace-objects", *args],
            cwd=repository,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise CaptureError("Git evidence query failed") from exc
    return completed.stdout.strip()


def _read_text(path: Path, *, label: str) -> str:
    """Read a UTF-8 evidence input without accepting missing files."""
    try:
        value = path.read_bytes().decode("utf-8")
    except (OSError, UnicodeError) as exc:
        raise CaptureError(f"{label} could not be read") from exc
    _validate_text(value, label=label)
    return value


def _read_json(path: Path, *, label: str) -> Mapping[str, Any]:
    """Read one JSON evidence input as an object."""
    return json_object(_read_text(path, label=label), label=label)


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Prevent a later field from silently replacing an earlier result."""
    if len(dict(pairs)) != len(pairs):
        raise CaptureError("duplicate JSON field")
    return dict(pairs)


def json_object(text: str, *, label: str) -> Mapping[str, Any]:
    """Decode the exact bytes previously checked by the packet reader."""
    try:
        value = json.loads(text, object_pairs_hook=_unique)
    except json.JSONDecodeError as exc:
        raise CaptureError(f"{label} is not valid JSON") from exc
    if not isinstance(value, Mapping):
        raise CaptureError(f"{label} must be a JSON object")
    validate_public_json(value)
    return value


def _hash_contracts(repository: Path, paths: Sequence[str]) -> dict[str, str]:
    """Validate and hash the fixed public fixture list."""
    hashes: dict[str, str] = {}
    for relative in paths:
        path = repository / relative
        _read_json(path, label=relative)
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise CaptureError(f"{relative} could not be hashed") from exc
        hashes[relative] = hashlib.sha256(data).hexdigest()
    return hashes


def _dirty_paths(status: str) -> tuple[str, ...]:
    """Extract changed repository paths from porcelain status output."""
    paths: list[str] = []
    for line in status.splitlines():
        if not line or line.startswith("## "):
            continue
        raw = line[3:].strip() if len(line) >= 3 else ""
        if " -> " in raw:
            raw = raw.rsplit(" -> ", maxsplit=1)[-1]
        paths.append(raw)
    return tuple(paths)


def _validate_worktree(status: str, explained: Sequence[str]) -> bool:
    """Require a clean worktree except for explicitly named paths."""
    dirty = _dirty_paths(status)
    unexplained = sorted(set(dirty) - set(explained))
    if unexplained:
        raise CaptureError(
            "worktree has unexplained paths: " + ", ".join(unexplained)
        )
    return not dirty


@dataclass(frozen=True, slots=True)
class Checkout:
    """Git identity and cleanliness observed at a gate boundary."""

    sha: str
    branch: str
    tree: str
    status: str
    clean: bool


def checkout(repository: Path, explained: Sequence[str]) -> Checkout:
    """Reject hidden index changes even when status appears clean."""
    branch = _run_git(repository, "symbolic-ref", "--short", "HEAD")
    _validate_text(branch, label="gate branch")
    sha = _validate_sha(_run_git(repository, "rev-parse", "HEAD"))
    tree = _validate_sha(_run_git(repository, "rev-parse", "HEAD^{tree}"))
    status = _run_git(
        repository,
        "status",
        "--porcelain",
        "--branch",
        "--untracked-files=all",
    )
    index = _run_git(repository, "ls-files", "-v", "-z")
    if not branch or any(
        not item.startswith("H ") for item in index.split("\0") if item
    ):
        raise CaptureError("expected a branch and visible index entries")
    return Checkout(
        sha, branch, tree, status, _validate_worktree(status, explained)
    )


def _field(log: str, key: str) -> str:
    values = re.findall(rf"^{key}=(.*)$", log, re.MULTILINE)
    if len(values) != 1:
        raise CaptureError(f"expected one gate {key}")
    return values[0]


def load_gate(path: Path, sha: str) -> str:
    """Check the separately sealed original before consuming its fields."""
    if path.name != "gate.log" or path.parent.parent.name != sha:
        raise CaptureError("expected a gate execution for HEAD")
    log = read_members(path.parent, {"gate.log"})["gate.log"]
    if path.parent.name != "gate-" + _field(log, "gate_execution_id"):
        raise CaptureError("wrong gate execution directory")
    return log


def _gate_run(
    log: str, kind: str, evidence: AcceptanceEvidence
) -> dict[str, str]:
    """Bind the gate to the actual source, not just the collection time."""
    parse_gate_log(log, expected_sha=evidence.source.sha)
    run = {
        key: _field(log, key)
        for key in (
            "gate",
            "gate_execution_id",
            "branch",
            "git_tree",
            "clean_before",
            "clean_after",
            "output_sha256",
        )
    }
    if (
        run["gate"] != kind
        or not re.fullmatch("[a-f0-9]{32}", run["gate_execution_id"])
        or run["branch"] != evidence.source.branch
        or run["git_tree"] != _validate_sha(evidence.source.tree)
    ):
        raise CaptureError("inconsistent gate identity")
    if (
        run["clean_before"] not in {"true", "false"}
        or run["clean_after"] != run["clean_before"]
        or not re.fullmatch("[a-f0-9]{64}", run["output_sha256"])
    ):
        raise CaptureError("inconsistent gate execution")
    return run


def _members(
    destination: Path,
    evidence: AcceptanceEvidence,
    report: Mapping[str, Any],
    logs: tuple[str, str],
) -> dict[str, str]:
    """Render only validated, bounded fields, never arbitrary log output."""
    sha = _validate_sha(evidence.source.sha)
    runs = {
        "focused": _gate_run(logs[0], "focused", evidence),
        "full": _gate_run(logs[1], "full", evidence),
    }
    identities = {k: run["gate_execution_id"] for k, run in runs.items()}
    if identities["focused"] == identities["full"]:
        raise CaptureError("reused gate identity")
    clean = evidence.source.clean and all(
        run["clean_before"] == "true" for run in runs.values()
    )
    if not re.fullmatch(r"ci-[a-zA-Z0-9_-]+", evidence.ci_execution_id):
        raise CaptureError("invalid CI execution ID")
    matrix = validate_ci(report, sha=sha, branch=evidence.source.branch)
    if evidence.gates != GateEvidence(0, 0, matrix):
        raise CaptureError("gate summary does not match verified results")
    focused_digest, full_digest = (
        hashlib.sha256(log.encode()).hexdigest() for log in logs
    )
    manifest = {
        "execution_id": destination.name,
        "ci_execution_id": evidence.ci_execution_id,
        "gate_execution_ids": identities,
        "bot_sha": sha,
        "branch": evidence.source.branch,
        "git_tree": evidence.source.tree,
        "worktree_clean": clean,
        "fixture_sha256": evidence.hashes.fixture_sha256,
        "http_body_sha256": evidence.hashes.http_body_sha256,
        "focused_exit_code": evidence.gates.focused_exit_code,
        "full_gate_exit_code": evidence.gates.full_gate_exit_code,
        "focused_log_sha256": focused_digest,
        "full_gate_log_sha256": full_digest,
        "python_matrix": matrix,
        "generated_at": evidence.generated_at,
    }
    validate_public_json(manifest)
    validate_public_json(report)

    def receipt(kind: str, digest: str, result: int) -> str:
        values = "".join(f"{k}={v}\n" for k, v in runs[kind].items())
        return (
            f"bot_sha={sha}\n{values}log_sha256={digest}\nexit_code={result}\n"
        )

    return {
        "acceptance.json": json.dumps(manifest, sort_keys=True, indent=2)
        + "\n",
        "fixture-sha256.txt": hash_lines(evidence.hashes.fixture_sha256),
        "http-body-sha256.txt": hash_lines(evidence.hashes.http_body_sha256),
        "focused-tests.log": receipt(
            "focused", focused_digest, evidence.gates.focused_exit_code
        ),
        "full-gate.log": receipt(
            "full", full_digest, evidence.gates.full_gate_exit_code
        ),
        "python-matrix.json": json.dumps(report, sort_keys=True, indent=2)
        + "\n",
        "worktree.txt": f"clean={clean}\n",
    }


def write_artifact(
    repository: Path,
    output_root: Path,
    evidence: AcceptanceEvidence,
    inputs: ArtifactInputs,
) -> Path:
    """Validate both log receipts and retain each capture independently."""
    _validate_text(evidence.source.status, label="worktree evidence")
    destination = new_packet(
        repository, output_root, evidence.source.sha, "contract"
    )
    write_members(
        destination,
        _members(
            destination,
            evidence,
            inputs.python_matrix,
            (inputs.focused_log, inputs.full_gate_log),
        ),
    )
    return destination


def _contract_hashes(root: Path) -> ContractHashes:
    """Recompute all expected names and hashes from the actual checkout."""
    return ContractHashes(
        fixture_sha256=_hash_contracts(root, A2UI_FIXTURES),
        http_body_sha256=_hash_contracts(root, HTTP_GOLDENS),
    )


def _original(packet: Path, key: str) -> str:
    """Resolve a gate ID within this SHA, never an arbitrary input path."""
    if not re.fullmatch(r"[a-f0-9]{32}", key):
        raise CaptureError("invalid gate execution ID")
    return load_gate(
        packet.parent / f"gate-{key}" / "gate.log", packet.parent.name
    )


def verify_packet(
    packet: Path, *, sha: str, branch: str, repository: Path = _ROOT
) -> dict[str, Any]:
    """Check bytes and recompute the decision for the requested checkout."""
    if packet.parent.name != _validate_sha(sha) or not re.fullmatch(
        r"contract-[a-zA-Z0-9_-]+", packet.name
    ):
        raise CaptureError("unexpected packet SHA")
    files = read_members(
        packet,
        {
            "acceptance.json",
            "fixture-sha256.txt",
            "http-body-sha256.txt",
            "focused-tests.log",
            "full-gate.log",
            "python-matrix.json",
            "worktree.txt",
        },
    )
    try:
        manifest = json.loads(
            files["acceptance.json"], object_pairs_hook=_unique
        )
        report = json.loads(
            files["python-matrix.json"], object_pairs_hook=_unique
        )
        if (
            not isinstance(report, dict)
            or not isinstance(manifest, dict)
            or not isinstance(manifest["worktree_clean"], bool)
            or datetime.fromisoformat(manifest["generated_at"]).tzinfo != UTC
        ):
            raise CaptureError("invalid evidence fields")
        gates = GateEvidence(
            parse_gate_log(files["focused-tests.log"], expected_sha=sha),
            parse_gate_log(files["full-gate.log"], expected_sha=sha),
            validate_ci(report, sha=sha, branch=branch),
        )
        evidence = AcceptanceEvidence(
            source=Checkout(
                sha=sha,
                branch=branch,
                tree=_run_git(repository, "rev-parse", "HEAD^{tree}"),
                status="",
                clean=manifest["worktree_clean"],
            ),
            ci_execution_id=manifest["ci_execution_id"],
            hashes=_contract_hashes(repository),
            gates=gates,
            generated_at=manifest["generated_at"],
        )
        ids = manifest["gate_execution_ids"]
        if files != _members(
            packet,
            evidence,
            report,
            (
                _original(packet, ids["focused"]),
                _original(packet, ids["full"]),
            ),
        ):
            raise CaptureError("inconsistent packet contents")
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise CaptureError("invalid contract packet") from exc
    return manifest


def load_ci(path: Path, sha: str) -> Mapping[str, Any]:
    """Read only a complete collector output from this SHA directory."""
    if path.parent.parent.name != sha or path.name != "github-ci.json":
        raise CaptureError("expected the collected CI packet for HEAD")
    members = read_members(path.parent, {"github-ci.json"})
    return json_object(members["github-ci.json"], label="CI")


def capture_evidence(repository: Path, options: CaptureOptions) -> Path:
    """Capture fixed fixtures and gate evidence for the current Git SHA."""
    start = checkout(repository, options.allow_explained_paths)
    branch, bot_sha = start.branch, start.sha
    for log in (options.focused_log, options.full_gate_log):
        if (
            log.absolute().parent.parent
            != options.output_root.absolute() / bot_sha
        ):
            raise CaptureError("gate logs must share the output SHA directory")
    focused_log = load_gate(options.focused_log, bot_sha)
    full_gate_log = load_gate(options.full_gate_log, bot_sha)
    focused_exit = parse_gate_log(focused_log, expected_sha=bot_sha)
    full_exit = parse_gate_log(full_gate_log, expected_sha=bot_sha)
    matrix_value = load_ci(options.python_matrix, bot_sha)
    matrix = validate_ci(matrix_value, sha=bot_sha, branch=branch)
    evidence = AcceptanceEvidence(
        source=start,
        ci_execution_id=options.python_matrix.parent.name,
        hashes=_contract_hashes(repository),
        gates=GateEvidence(
            focused_exit_code=focused_exit,
            full_gate_exit_code=full_exit,
            python_matrix=matrix,
        ),
        generated_at=datetime.now(UTC).isoformat(),
    )
    if checkout(repository, options.allow_explained_paths) != start:
        raise CaptureError("checkout changed during capture")
    return write_artifact(
        repository,
        options.output_root,
        evidence,
        ArtifactInputs(
            focused_log=focused_log,
            full_gate_log=full_gate_log,
            python_matrix=matrix_value,
        ),
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the mutation-free evidence capture CLI."""
    parser = argparse.ArgumentParser(
        description="Capture current-SHA sanitized Bot contract evidence."
    )
    parser.add_argument("--verify-packet", type=Path)
    parser.add_argument("--focused-log", type=Path)
    parser.add_argument("--full-gate-log", type=Path)
    parser.add_argument("--python-matrix", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument(
        "--allow-explained-path",
        action="append",
        default=[],
        help="Allow one explicitly documented dirty worktree path.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run evidence capture and return a safe CLI status."""
    parser = build_parser()
    args = parser.parse_args(argv)
    inputs = (
        args.focused_log,
        args.full_gate_log,
        args.python_matrix,
        args.output_root,
    )
    try:
        if args.verify_packet:
            if any(inputs) or args.allow_explained_path:
                parser.error("--verify-packet must be used alone")
            destination = args.verify_packet
            verify_packet(
                destination,
                sha=_run_git(_ROOT, "rev-parse", "HEAD"),
                branch=_run_git(_ROOT, "symbolic-ref", "--short", "HEAD"),
            )
        else:
            if not all(inputs):
                parser.error(
                    "capture requires both logs, CI file and output root"
                )
            options = CaptureOptions(*inputs, tuple(args.allow_explained_path))
            destination = capture_evidence(_ROOT, options)
    except CaptureError as exc:
        print(f"contract evidence rejected: {exc}", file=sys.stderr)
        return 2
    print(destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
