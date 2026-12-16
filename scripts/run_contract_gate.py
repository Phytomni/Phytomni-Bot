# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
"""Run a fixed local contract gate and seal its execution-time receipt."""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path

from scripts.capture_contract_evidence import checkout
from scripts.ci_evidence import CaptureError
from scripts.evidence_packet import new_packet, write_members

FOCUSED_FILES = (
    "tests/unit/test_lifecycle_contract.py",
    "tests/server/test_lifecycle_invariants_http.py",
    "tests/server/test_agent_capabilities.py",
    "tests/server/test_a2ui_actions_http.py",
    "tests/server/test_a2ui_review_http.py",
    "tests/server/test_a2ui_contract_fixtures.py",
    "tests/server/test_a2ui_limits.py",
    "tests/server/test_api_chat_streaming.py",
    "tests/server/test_api_runs_status.py",
    "tests/server/test_api_runs_list.py",
    "tests/server/test_locale_http.py",
    "tests/agents/test_locale_propagation.py",
    "tests/unit/test_csv_upload_validation.py",
    "tests/server/test_attachment_validation_http.py",
    "tests/unit/test_artifact_roles.py",
    "tests/unit/test_terminal_report.py",
    "tests/server/test_scientific_execution_projection.py",
    "tests/agents/test_expert_router.py",
    "tests/server/test_query_route.py",
    "tests/server/test_expert_contract_http.py",
    "tests/unit/test_stage_trace.py",
    "tests/server/test_data_agent_native_http.py",
    "tests/agents/test_chat_a2ui_graph.py",
    "tests/unit/test_contract_evidence_docs.py",
    "tests/unit/scripts/test_capture_contract_evidence.py",
    "tests/unit/scripts/test_ci_evidence.py",
    "tests/unit/scripts/test_collect_ci_evidence.py",
    "tests/server/test_research_delegation.py",
)

_COMMANDS = {
    "focused": ("uv", "run", "pytest", *FOCUSED_FILES, "-q"),
    "full": ("make", "full"),
}


def _execute(root: Path, kind: str) -> tuple[int, str]:
    """Stream private diagnostics to stderr, retaining only their digest."""
    digest = hashlib.sha256()
    # A parent make or pytest invocation must not narrow or skip the gate.
    env = dict(os.environ, UV_NO_SYNC="1")
    for name in (
        "MAKEFLAGS",
        "GNUMAKEFLAGS",
        "MFLAGS",
        "MAKELEVEL",
        "MAKEFILES",
        "MAKEOVERRIDES",
        "PYTEST_ADDOPTS",
        "PYTEST_PLUGINS",
    ):
        env.pop(name, None)
    with subprocess.Popen(
        _COMMANDS[kind],
        cwd=root,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    ) as process:
        stream = process.stdout
        assert stream is not None
        while block := stream.read(65536):
            digest.update(block)
            sys.stderr.buffer.write(block)
        return process.wait(), digest.hexdigest()


def run_gate(
    root: Path,
    kind: str,
    output: Path,
    explained: tuple[str, ...] = (),
) -> tuple[Path, int]:
    """Reserve an attempt before execution and seal only stable inputs."""
    before = checkout(root, explained)
    folder = new_packet(root, output, before.sha, "gate")
    execution_id = folder.name.removeprefix("gate-")
    code, digest = _execute(root, kind)
    after = checkout(root, explained)
    if before != after:
        raise CaptureError("checkout changed during gate execution")
    log = (
        f"bot_sha={before.sha}\ngate={kind}\n"
        f"gate_execution_id={execution_id}\n"
        f"branch={before.branch}\ngit_tree={before.tree}\n"
        f"clean_before={str(before.clean).lower()}\n"
        f"clean_after={str(after.clean).lower()}\n"
        f"output_sha256={digest}\nexit_code={code}\n"
    )
    write_members(folder, {"gate.log": log})
    return folder / "gate.log", code


def main() -> int:
    """Print just the new log path on stdout, keeping the process status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gate", choices=tuple(_COMMANDS))
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--allow-explained-path", action="append", default=[])
    args = parser.parse_args()
    try:
        path, code = run_gate(
            Path(__file__).resolve().parents[1],
            args.gate,
            args.output_root,
            tuple(args.allow_explained_path),
        )
    except (CaptureError, OSError):
        sys.exit("gate execution failed or checkout changed")
    print(path)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
