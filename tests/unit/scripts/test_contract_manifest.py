# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Tests for contract pack MANIFEST.sha256 generation and checks."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from scripts.contract_manifest import (
    MANIFEST_NAME,
    build_manifest,
    check_manifest,
    main,
    manifest_digest,
)

pytestmark = pytest.mark.unit


def _pack(tmp_path: Path) -> Path:
    pack = tmp_path / "demo" / "v1"
    (pack / "fixtures" / "valid").mkdir(parents=True)
    (pack / "README.md").write_bytes(b"readme\n")
    (pack / "fixtures" / "valid" / "a.json").write_bytes(b"{}")
    return pack


def test_manifest_lists_sorted_relative_paths(tmp_path: Path) -> None:
    """Lines are sha256sum-style and sorted by relative path."""
    pack = _pack(tmp_path)
    text = build_manifest(pack)
    readme = hashlib.sha256(b"readme\n").hexdigest()
    fixture = hashlib.sha256(b"{}").hexdigest()
    assert text == (f"{readme}  README.md\n{fixture}  fixtures/valid/a.json\n")


def test_check_detects_tamper_extra_and_missing(tmp_path: Path) -> None:
    """Changed, added, and removed files are each reported."""
    pack = _pack(tmp_path)
    (pack / MANIFEST_NAME).write_text(build_manifest(pack), encoding="utf-8")
    assert check_manifest(pack) == []
    (pack / "README.md").write_bytes(b"changed\n")
    (pack / "extra.json").write_bytes(b"[]")
    (pack / "fixtures" / "valid" / "a.json").unlink()
    problems = check_manifest(pack)
    assert "digest_mismatch: README.md" in problems
    assert "unlisted_file: extra.json" in problems
    assert "missing_file: fixtures/valid/a.json" in problems


def test_missing_manifest_is_reported(tmp_path: Path) -> None:
    """A pack without a manifest never passes."""
    assert check_manifest(_pack(tmp_path)) == ["missing_manifest"]


def test_manifest_digest_hashes_manifest_bytes(tmp_path: Path) -> None:
    """The outer lock is the SHA-256 of the manifest file bytes."""
    pack = _pack(tmp_path)
    (pack / MANIFEST_NAME).write_text(build_manifest(pack), encoding="utf-8")
    expected = hashlib.sha256((pack / MANIFEST_NAME).read_bytes())
    assert manifest_digest(pack) == expected.hexdigest()


@pytest.mark.parametrize(
    "content",
    [
        f"{'z' * 64}  README.md\n",
        f"{'A' * 64}  README.md\n",
        "abc  README.md\n",
        f"{'a' * 64} README.md\n",
        f"{'a' * 64}  \n",
        f"{'a' * 64}  README.md\n\n",
        f"{'a' * 64}  README.md\n{'b' * 64}  README.md\n",
    ],
)
def test_check_rejects_malformed_manifest(
    tmp_path: Path, content: str
) -> None:
    """Non-hex, uppercase, short, blank, or duplicate lines fail check."""
    pack = _pack(tmp_path)
    (pack / MANIFEST_NAME).write_text(content, encoding="utf-8")
    problems = check_manifest(pack)
    assert len(problems) == 1
    assert problems[0].startswith("malformed_manifest: ")


def test_cli_write_check_and_digest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI write, check, and digest subcommands return expected codes."""
    pack = _pack(tmp_path)
    assert main(["write", str(pack)]) == 0
    assert (pack / MANIFEST_NAME).read_text(encoding="utf-8") == (
        build_manifest(pack)
    )

    assert main(["check", str(pack)]) == 0
    captured = capsys.readouterr()
    assert captured.err == ""

    assert main(["digest", str(pack)]) == 0
    captured = capsys.readouterr()
    assert captured.out == (f"{manifest_digest(pack)}  {pack.as_posix()}\n")

    (pack / "README.md").write_bytes(b"tampered\n")
    assert main(["check", str(pack)]) == 1
    captured = capsys.readouterr()
    assert f"{pack.as_posix()}: digest_mismatch: README.md" in captured.err
