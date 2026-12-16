# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Decide on an archived candidate offline. Never build or publish here."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from functools import cached_property
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

from scripts import release_gate as gate
from scripts.capture_contract_evidence import (
    SUPPORTED_PYTHON,
    ensure_output_root,
    json_object,
    verify_packet,
)
from scripts.ci_evidence import REPOSITORY, CaptureError, validate_ci
from scripts.evidence_packet import (
    MissingEvidenceError,
    hash_lines,
    read_members,
    write_members,
)
from scripts.release_scope import (
    RuleError,
    check_results,
    fields,
    minimum_checks,
    require,
    utc,
)
from scripts.wheel_contents import inspect_wheel
from scripts.wheel_smoke import package_snapshot


def check_dependencies(record: dict[str, Any], inputs: list[str]) -> None:
    """Compare resolved groups to the project's applicable declarations."""
    packages = record["dependencies"]
    direct, indirect = packages["direct"], packages["transitive"]
    require(
        not direct.keys() & indirect.keys()
        and packages
        == package_snapshot(
            inputs, direct | indirect, python=record["python"]
        ),
        "incorrect dependency partition",
    )


def digest(path: Path) -> str:
    """Hash only regular, unlinked evidence."""
    require(path.resolve() == path and path.is_file(), "unsafe evidence file")
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Candidate:
    """Share only verified inputs across independent decision rules."""

    def __init__(self, root: Path, bundle: Path) -> None:
        self.root = root
        self.bundle = bundle
        self.folder = bundle / "candidate"
        self.sha = gate.git(root, "rev-parse", "--verify", "HEAD")
        self.branch = gate.git(root, "branch", "--show-current")

    @cached_property
    def project(self) -> dict[str, Any]:
        """Read the checkout's single version source."""
        return gate.project_metadata(self.root)

    @cached_property
    def wheel(self) -> Path:
        """Locate exactly one archived wheel."""
        require(self.folder.resolve() == self.folder, "linked candidate")
        return gate.single_wheel(self.folder)

    def _read_manifest(self) -> bytes:
        """Require an exact candidate packet including its last-write seal."""
        path = self.folder / "dependencies.json"
        seal = self.folder / "checksums.sha256"
        if not path.exists() or not seal.exists():
            raise FileNotFoundError("missing candidate records")
        require(path.resolve() == path and path.is_file(), "unsafe manifest")
        data = path.read_bytes()
        expected = {
            path.name: hashlib.sha256(data).hexdigest(),
            self.wheel.name: digest(self.wheel),
        }
        require(
            seal.resolve() == seal
            and seal.is_file()
            and set(self.folder.iterdir()) == {path, self.wheel, seal}
            and seal.read_bytes() == hash_lines(expected).encode(),
            "candidate checksum or membership mismatch",
        )
        return data

    @cached_property
    def _manifest_bytes(self) -> bytes:
        """Parse and hash the same sealed installation record."""
        return self._read_manifest()

    @cached_property
    def manifest(self) -> dict[str, Any]:
        """Decode only the verified bytes, preserving line endings."""
        return dict(
            json_object(self._manifest_bytes.decode(), label="candidate")
        )

    def _read_review(self) -> str:
        """Read the owner record and verify its seal as one operation."""
        folder = self.bundle / "review"
        if not (folder / "checksums.sha256").exists():
            raise FileNotFoundError("missing owner packet")
        return read_members(folder, {"review.json"})["review.json"]

    @cached_property
    def _review_text(self) -> str:
        """Bind the owner decision and its digest to one UTF-8 input."""
        return self._read_review()

    @cached_property
    def review(self) -> dict[str, Any]:
        """Check the immutable, owner-approved review envelope."""
        record = dict(json_object(self._review_text, label="review"))
        fields(record, "reviewer", "archive_id")
        require(
            record["candidate_sha"] == self.sha
            and record["branch"] == self.branch
            and bool(self.branch),
            "review identity mismatch",
        )
        return record

    @cached_property
    def contract(self) -> Path:
        """Accept a single referenced contract execution, never a path."""
        name = self.review["contract_id"]
        require(
            bool(re.fullmatch("contract-[a-zA-Z0-9_-]+", name)),
            "invalid contract ID",
        )
        return self.bundle / self.sha / name

    @cached_property
    def local(self) -> dict[str, Any]:
        """Revalidate both offline checks, all fixture digests and CI."""
        return verify_packet(
            self.contract,
            sha=self.sha,
            branch=self.branch,
            repository=self.root,
        )

    @cached_property
    def _sources(self) -> dict[str, bytes]:
        """Compare exactly the build inputs without running a build."""
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp)
            return gate.verified_sources(self.root, source, self.sha)

    @cached_property
    def scope(self) -> dict[str, set[str]]:
        """Derive the common minimum for live and external sign-off."""
        return minimum_checks(
            self.root, self.project["version"], self.review["base_tag"]
        )

    def identity(self) -> None:
        """Bind checkout, requested SHA, candidate archive and review."""
        require(self.sha == os.environ["RELEASE_SHA"], "requested SHA differs")
        require(
            self.sha
            == self.manifest["candidate_sha"]
            == self.review["candidate_sha"],
            "candidate SHA differs",
        )

    def version(self) -> None:
        """Bind version declaration, approved version, tag and metadata."""
        version = self.project["version"]
        gate.check_version(self.root, version, self.sha)
        require(
            self.manifest["version"] == version
            and self.manifest["tag"] == "v" + version,
            "wrong archived version or tag",
        )
        require(
            inspect_wheel(
                self.wheel, version, self._sources, self.project["scripts"]
            )
            == self.manifest["builder"],
            "wheel builder mismatch",
        )

    def clean(self) -> None:
        """Reject staged, unstaged, hidden and uncommitted source changes."""
        gate.check_clean(self.root)
        require(bool(self._sources), "no build inputs")

    def offline(self) -> None:
        """Inspect the focused and full gate records, not a pass flag."""
        require(
            self.local["worktree_clean"] is True
            and self.review["contract_sha256"]
            == digest(self.contract / "checksums.sha256"),
            "dirty or mismatched offline evidence",
        )

    def _read_ci(self) -> str:
        original = self.contract.parent / self.local["ci_execution_id"]
        return read_members(original, {"github-ci.json"})["github-ci.json"]

    @cached_property
    def _ci_text(self) -> str:
        """Use the same sealed original for review and pre-tag comparison."""
        return self._read_ci()

    def ci(self) -> None:
        """Verify original CI and compare with the embedded run attempts."""
        ci = json_object(self._ci_text, label="CI")
        validate_ci(ci, sha=self.sha, branch=self.branch)
        embedded = (self.contract / "python-matrix.json").read_text("utf-8")
        require(
            ci == json_object(embedded, label="matrix"),
            "different CI executions",
        )

    def installations(self) -> None:
        """Check three separate Python reports bound to one exact file."""
        manifest = self.manifest
        actual = digest(self.wheel)
        require(
            manifest["mode"] == "release-prepare"
            and manifest["wheel"] == self.wheel.name
            and manifest["size"] == self.wheel.stat().st_size
            and manifest["sha256"] == actual == self.review["wheel_sha256"]
            and manifest["contents"] == manifest["result"] == "passed",
            "not the reviewed formal wheel",
        )
        installs = manifest["runtime"]
        require(
            set(installs) == set(SUPPORTED_PYTHON), "incomplete install matrix"
        )
        for py, record in installs.items():
            gate.check_install(record, self.project, py, actual)

    def documents(self) -> None:
        """Require an explicit review of current release and upgrade notes."""
        row = self.review["documents"]
        fields(row, "reviewer", "evidence")
        changes = self.root / "CHANGELOG.md"
        upgrade = self.root / "docs/ops/upgrading.md"
        version = re.escape(self.project["version"])
        require(
            row["result"] == "passed"
            and row["changelog"] == digest(changes)
            and row["upgrading"] == digest(upgrade)
            and bool(upgrade.read_text("utf-8").strip())
            and bool(
                re.search(
                    rf"^## \[{version}\](?:\s|$)",
                    changes.read_text("utf-8"),
                    re.MULTILINE,
                )
            ),
            "missing or stale release documentation review",
        )

    def live(self) -> None:
        """Require business completion, not only admission."""
        check_results(
            self.review["live"], self.scope["live"], self.sha, live=True
        )

    def external(self) -> None:
        """Pair each necessary owner and staging record to this candidate."""
        check_results(
            self.review["external"],
            self.scope["external"],
            self.sha,
            live=False,
        )

    def blockers(self) -> None:
        """Require the special investigation and a clean blocker register."""
        row = self.review["blockers"]
        fields(row, "reviewer", "evidence")
        require(
            row["p0"] == []
            and row["open"] == []
            and row["data_root_cause"] == "resolved",
            "open blockers or unresolved DataAgent root cause",
        )

    def snapshot(self) -> None:
        """Validate traceability and the separate development installation."""
        item = self.manifest
        fields(item, "os", "architecture", "builder", "uv", "build_python")
        require(
            item["repository"] == REPOSITORY
            and bool(re.fullmatch("[a-f0-9]{32}", item["execution_id"]))
            and utc(item["built_utc"])
            <= utc(item["verified_utc"])
            <= datetime.now(UTC)
            and self.review["dependencies_sha256"]
            == hashlib.sha256(self._manifest_bytes).hexdigest(),
            "invalid or unreviewed dependency snapshot",
        )
        gate.check_install(
            item["development"],
            self.project,
            SUPPORTED_PYTHON[0],
            item["sha256"],
        )
        requirements = self.project["dependencies"]
        for record in item["runtime"].values():
            check_dependencies(record, requirements)
        extras = self.project["optional-dependencies"]
        check_dependencies(
            item["development"], requirements + extras["dev"] + extras["demo"]
        )
        require(
            gate.git(self.root, "rev-parse", "HEAD") == self.sha
            and gate.git(self.root, "branch", "--show-current") == self.branch,
            "checkout moved during evaluation",
        )
        gate.check_clean(self.root)

    def receipt(self) -> dict[str, Any]:
        """Bind a technical pass to the exact reviewed bytes and exceptions."""
        return {
            "version": self.project["version"],
            "tag": self.manifest["tag"],
            "branch": self.branch,
            "candidate_execution_id": self.manifest["execution_id"],
            "contract_id": self.contract.name,
            "ci_execution_id": self.local["ci_execution_id"],
            "ci_sha256": hashlib.sha256(self._ci_text.encode()).hexdigest(),
            "wheel_sha256": self.manifest["sha256"],
            "dependencies_sha256": self.review["dependencies_sha256"],
            "review_sha256": hashlib.sha256(
                self._review_text.encode()
            ).hexdigest(),
            "exceptions": [
                {
                    "section": section,
                    "scope": name,
                    "expires_utc": row["exception"]["expires_utc"],
                }
                for section in ("live", "external")
                for name, row in self.review[section]["results"].items()
                if "exception" in row
            ],
        }

    def confirm_inputs(self) -> None:
        """Reject a changed archive before returning a passing receipt."""
        require(
            self._read_manifest() == self._manifest_bytes
            and digest(self.wheel) == self.manifest["sha256"]
            and verify_packet(
                self.contract,
                sha=self.sha,
                branch=self.branch,
                repository=self.root,
            )
            == self.local,
            "candidate or contract changed during evaluation",
        )
        self.offline()
        require(self._read_ci() == self._ci_text, "CI evidence changed")
        self.ci()
        require(
            self._read_review() == self._review_text,
            "review changed during evaluation",
        )


_RULES = (
    (Candidate.identity, "HEAD / candidate / review", "release owner"),
    (Candidate.version, "package / tag / metadata", "release owner"),
    (Candidate.clean, "index / committed build inputs", "maintainer"),
    (Candidate.offline, "contract packet / gate logs", "Bot QA"),
    (Candidate.ci, "original CI / archived matrix", "CI owner"),
    (Candidate.installations, "wheel / three installs", "packaging"),
    (Candidate.documents, "CHANGELOG / upgrades / review", "editor"),
    (Candidate.live, "live cases / approved scope", "QA"),
    (Candidate.external, "consumer / staging sign-off", "integration owners"),
    (Candidate.blockers, "blockers / DataAgent", "release owner"),
    (
        Candidate.snapshot,
        "checksums / dependencies / archive",
        "release owner",
    ),
)


def evaluate(candidate: Candidate) -> dict[str, Any]:
    """Always report all eleven conditions; a known failure wins."""
    rules: dict[str, dict[str, str]] = {}
    receipt = {}
    for number, (check, evidence, owner) in enumerate(_RULES, 1):
        try:
            check(candidate)
            if check is Candidate.snapshot and all(
                row["status"] == "PASS" for row in rules.values()
            ):
                receipt = candidate.receipt()
                candidate.confirm_inputs()
        except (
            KeyError,
            OSError,
            MissingEvidenceError,
            subprocess.CalledProcessError,
        ):
            status, reason = (
                "INCOMPLETE",
                "required evidence or input unavailable",
            )
        except RuleError as error:
            status, reason = "BLOCKED", str(error)
        except (
            ValueError,
            CaptureError,
            TypeError,
            AttributeError,
            BadZipFile,
        ):
            status, reason = "BLOCKED", f"invalid or inconsistent {evidence}"
        else:
            status, reason = "PASS", "verified"
        rules[f"R{number:02}"] = {
            "status": status,
            "evidence": evidence,
            "owner": owner,
            "reason": reason,
        }
    statuses = {row["status"] for row in rules.values()}
    status = next(
        s for s in ("BLOCKED", "INCOMPLETE", "PASS") if s in statuses
    )
    return {
        **(receipt if status == "PASS" else {}),
        "candidate_sha": candidate.sha,
        "status": status,
        "rules": rules,
        "checked_utc": datetime.now(UTC).isoformat(),
    }


def main() -> int:
    """Write a fresh sibling receipt; never mutate an evidence packet."""
    root = Path.cwd()
    source = Path(os.environ.get("RELEASE_EVIDENCE", ""))
    bundle = ensure_output_root(root, source)
    require(
        source == bundle and bundle.is_dir() and bundle != bundle.parent,
        "set RELEASE_EVIDENCE to an unlinked external directory",
    )
    candidate = Candidate(root, bundle)
    report = evaluate(candidate)
    destination = Path(tempfile.mkdtemp(dir=bundle.parent, prefix="decision-"))
    record = json.dumps(report, sort_keys=True, indent=2) + "\n"
    write_members(destination, {"decision.json": record})
    for name, row in report["rules"].items():
        print(
            f"{name} {row['status']} {row['evidence']}: {row['reason']} "
            f"({row['owner']})"
        )
    print(f"{report['status']} (technical decision only)")
    print(f"decision={destination / 'decision.json'}")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (CaptureError, ValueError, OSError, subprocess.CalledProcessError):
        sys.exit(
            "release-check: invalid evidence path or unavailable checkout"
        )
