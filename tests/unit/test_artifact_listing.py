# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
"""Unit tests for the terminal artifact OBS listing helper."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from tests.support.outbound_fakes import CountingObsRuntime

from mcp_server_phytomni.storage import artifact_listing


async def test_async_sdk_listing_leases_list_and_each_metadata_head(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    """One LIST and two object HEADs consume three distinct OBS leases."""
    runtime = CountingObsRuntime(object())

    monkeypatch.setattr(
        artifact_listing,
        "list_object_metadata_page",
        lambda *_args, **_kwargs: (
            [
                artifact_listing.ObsListedObject(
                    "agent_data/u1/run0/summary.csv", None
                ),
                artifact_listing.ObsListedObject(
                    "agent_data/u1/run0/figure.png", None
                ),
            ],
            None,
        ),
    )
    monkeypatch.setattr(
        artifact_listing,
        "object_size",
        lambda _bucket, _key, **_kwargs: 37,
    )

    objects = await artifact_listing.list_artifact_objects_with_runtime(
        "/obs/phytomni/agent_data/u1/run0",
        bucket_name="phytomni",
        obs_runtime=runtime,
        mount_root=str(tmp_path),
    )

    assert [item.relative_path for item in objects] == [
        "summary.csv",
        "figure.png",
    ]
    assert runtime.calls == 3


async def test_async_sdk_listing_uses_sizes_from_list_response(
    tmp_path,
) -> None:
    """OBS LIST metadata avoids one sequential HEAD per result object."""

    def list_objects(**_kwargs):
        return SimpleNamespace(
            status=200,
            body=SimpleNamespace(
                contents=[
                    SimpleNamespace(
                        key="agent_data/u1/run0/summary.csv", size=37
                    ),
                    SimpleNamespace(
                        key="agent_data/u1/run0/figure.png", size=41
                    ),
                ],
                is_truncated=False,
                next_marker=None,
            ),
        )

    def unexpected_head(**_kwargs):
        raise AssertionError("LIST already returned object sizes")

    client = SimpleNamespace(
        listObjects=list_objects,
        getObjectMetadata=unexpected_head,
    )
    runtime = CountingObsRuntime(client)

    objects = await artifact_listing.list_artifact_objects_with_runtime(
        "/obs/phytomni/agent_data/u1/run0",
        bucket_name="phytomni",
        obs_runtime=runtime,
        mount_root=str(tmp_path),
    )

    assert [(item.relative_path, item.size_bytes) for item in objects] == [
        ("summary.csv", 37),
        ("figure.png", 41),
    ]
    assert runtime.calls == 1


async def test_async_sdk_listing_requests_only_the_remaining_limit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    """A bounded listing does not fetch a full 1000-object SDK page."""
    requested: list[int | None] = []

    def list_page(
        _bucket,
        prefix,
        marker,
        *,
        access,
        max_keys=None,
    ):
        del prefix, access
        assert isinstance(max_keys, int)
        requested.append(max_keys)
        start = 0 if marker is None else int(marker)
        objects = [
            artifact_listing.ObsListedObject(
                f"agent_data/u1/run0/{index}.txt", index
            )
            for index in range(start, start + int(max_keys))
        ]
        return objects, str(start + int(max_keys))

    monkeypatch.setattr(
        artifact_listing, "list_object_metadata_page", list_page
    )
    runtime = CountingObsRuntime(object())

    objects = await artifact_listing.list_artifact_objects_with_runtime(
        "/obs/phytomni/agent_data/u1/run0",
        bucket_name="phytomni",
        obs_runtime=runtime,
        mount_root=str(tmp_path),
        limit=201,
    )

    assert len(objects) == 201
    assert requested == [201]


@pytest.mark.parametrize("suffix", ["", ".backup"])
async def test_sdk_listing_reserves_exact_manifest_after_capped_page(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, suffix: str
) -> None:
    """Early punctuation in sorted keys cannot hide the root manifest."""
    base = "agent_data/u1/run0/"
    name = ".phytomni-artifacts.json"
    requested: list[tuple[str, int]] = []

    def page(_bucket, prefix, marker, *, access, max_keys):
        del access
        assert marker is None
        requested.append((prefix, max_keys))
        if prefix == base:
            return [
                artifact_listing.ObsListedObject(base + key, 8)
                for key in ("!summary.txt", ".a", ".log")
            ], base + ".log"
        return [
            artifact_listing.ObsListedObject(base + name + suffix, 12)
        ], None

    monkeypatch.setattr(artifact_listing, "list_object_metadata_page", page)
    runtime = CountingObsRuntime(object())
    listed = await artifact_listing.list_artifact_objects_with_runtime(
        "/obs/phytomni/agent_data/u1/run0",
        bucket_name="phytomni",
        obs_runtime=runtime,
        mount_root=str(tmp_path),
        limit=3,
    )

    assert requested == [(base, 3), (base + name, 1)]
    assert runtime.calls == 2
    expected = ["!summary.txt", ".a", ".log"]
    if not suffix:
        expected = [name, "!summary.txt", ".a"]
    assert [entry.relative_path for entry in listed] == expected


async def test_async_obsfs_listing_stops_after_limit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    """Mounted output enumeration stats at most cap+1 file objects."""
    bucket = "phytomni"
    run_dir = tmp_path / bucket / "agent_data" / "u1" / "run0"
    run_dir.mkdir(parents=True)
    for index in range(500):
        (run_dir / f"{index:04}.txt").write_bytes(b"x")
    manifest = run_dir / ".phytomni-artifacts.json"
    manifest.write_text('{"artifacts": []}', encoding="utf-8")

    original_scandir = artifact_listing.os.scandir

    class ManifestLastScandir:
        """Scandir double that yields the manifest entry last."""

        def __init__(self, path) -> None:
            with original_scandir(path) as entries:
                self._entries = sorted(
                    entries, key=lambda entry: entry.name == manifest.name
                )

        def __enter__(self):
            return iter(self._entries)

        def __exit__(self, *_args) -> None:
            return None

    monkeypatch.setattr(
        artifact_listing.os,
        "scandir",
        ManifestLastScandir,
    )

    visited: list[str] = []
    original_stat = artifact_listing.Path.stat

    def counting_stat(path, *args, **kwargs):
        if path.parent == run_dir:
            visited.append(path.name)
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(artifact_listing.Path, "stat", counting_stat)
    objects = await artifact_listing.list_artifact_objects_with_runtime(
        f"/obs/{bucket}/agent_data/u1/run0",
        bucket_name=bucket,
        obs_runtime=CountingObsRuntime(object()),
        mount_root=str(tmp_path),
        limit=201,
    )

    assert len(objects) == 201
    assert objects[0].relative_path == ".phytomni-artifacts.json"
    assert any(item.relative_path == manifest.name for item in objects)
    assert len(set(visited)) <= 201


def test_obsfs_branch_lists_files_as_public_paths(tmp_path):
    """When the obsfs bucket is mounted, files under output_dir are
    returned as /obs/<bucket>/<key> paths (recursive, dirs excluded)."""
    bucket = "phytomni"
    mount_root = tmp_path
    run_dir = mount_root / bucket / "agent_data" / "u1" / "run0"
    (run_dir / "sub").mkdir(parents=True)
    (run_dir / "fig1.png").write_bytes(b"x")
    (run_dir / "sub" / "table.csv").write_text("a,b")

    paths = artifact_listing.list_artifact_paths(
        f"/obs/{bucket}/agent_data/u1/run0",
        bucket_name=bucket,
        mount_root=str(mount_root),
    )

    assert sorted(paths) == [
        "/obs/phytomni/agent_data/u1/run0/fig1.png",
        "/obs/phytomni/agent_data/u1/run0/sub/table.csv",
    ]


def test_obsfs_branch_lists_objects_with_actual_sizes(tmp_path):
    """Mounted files expose stat sizes and private source paths internally."""
    bucket = "phytomni"
    mount_root = tmp_path
    run_dir = mount_root / bucket / "agent_data" / "u1" / "run0"
    run_dir.mkdir(parents=True)
    (run_dir / "summary.csv").write_bytes(b"abcde")

    objects = artifact_listing.list_artifact_objects(
        f"/obs/{bucket}/agent_data/u1/run0",
        bucket_name=bucket,
        mount_root=str(mount_root),
    )

    assert len(objects) == 1
    assert objects[0].relative_path == "summary.csv"
    assert objects[0].size_bytes == 5
    assert Path(objects[0].source_path).parts[-5:] == (
        "phytomni",
        "agent_data",
        "u1",
        "run0",
        "summary.csv",
    )
    assert objects[0].download_ref == (
        "/obs/phytomni/agent_data/u1/run0/summary.csv"
    )


def test_obsfs_object_listing_omits_symlinks(tmp_path):
    """A symlink inside the child directory cannot enter artifact listings."""
    bucket = "phytomni"
    mount_root = tmp_path
    run_dir = mount_root / bucket / "agent_data" / "u1" / "run0"
    run_dir.mkdir(parents=True)
    (run_dir / "summary.csv").write_bytes(b"safe")
    outside = tmp_path / "outside.csv"
    outside.write_bytes(b"private")
    (run_dir / "escaped.csv").symlink_to(outside)

    objects = artifact_listing.list_artifact_objects(
        f"/obs/{bucket}/agent_data/u1/run0",
        bucket_name=bucket,
        mount_root=str(mount_root),
    )

    assert [item.relative_path for item in objects] == ["summary.csv"]


def test_sdk_branch_used_when_obsfs_absent(monkeypatch, tmp_path):
    """With no obsfs mount, the SDK list path is used and its keys are
    converted to public paths."""
    calls = {}

    def fake_list_object_keys(bucket, prefix, *, access):
        calls["args"] = (bucket, prefix, access.client)
        return ["agent_data/u1/run0/fig1.png", "agent_data/u1/run0/x.txt"]

    monkeypatch.setattr(
        artifact_listing, "list_object_keys", fake_list_object_keys
    )

    paths = artifact_listing.list_artifact_paths(
        "/obs/phytomni/agent_data/u1/run0",
        bucket_name="phytomni",
        client=object(),
        mount_root=str(tmp_path),  # exists but no <mount>/phytomni dir
    )

    assert paths == [
        "/obs/phytomni/agent_data/u1/run0/fig1.png",
        "/obs/phytomni/agent_data/u1/run0/x.txt",
    ]
    assert calls["args"][0] == "phytomni"
    assert calls["args"][1] == "agent_data/u1/run0"


def test_sdk_branch_lists_objects_using_head_sizes(monkeypatch, tmp_path):
    """SDK object listings obtain actual sizes through the metadata seam."""
    monkeypatch.setattr(
        artifact_listing,
        "list_object_keys",
        lambda *args, **kwargs: [
            "agent_data/u1/run0/summary.csv",
            "agent_data/u1/other/secret.csv",
        ],
    )
    sizes = {}

    def fake_object_size(bucket, key, *, access):
        sizes[(bucket, key, access.client, access.mount_root)] = True
        return 37

    monkeypatch.setattr(artifact_listing, "object_size", fake_object_size)

    client = object()
    objects = artifact_listing.list_artifact_objects(
        "/obs/phytomni/agent_data/u1/run0",
        bucket_name="phytomni",
        client=client,
        mount_root=str(tmp_path),
    )

    assert [(item.relative_path, item.size_bytes) for item in objects] == [
        ("summary.csv", 37)
    ]
    assert list(sizes) == [
        (
            "phytomni",
            "agent_data/u1/run0/summary.csv",
            client,
            str(tmp_path),
        )
    ]


def test_obsfs_mounted_but_dir_absent_falls_back_to_sdk(monkeypatch, tmp_path):
    """obsfs bucket mounted but the specific run dir missing -> SDK list."""
    bucket = "phytomni"
    (tmp_path / bucket).mkdir()  # bucket root exists, run dir does not
    monkeypatch.setattr(
        artifact_listing,
        "list_object_keys",
        lambda *a, **k: ["agent_data/u1/run0/fig1.png"],
    )

    paths = artifact_listing.list_artifact_paths(
        "/obs/phytomni/agent_data/u1/run0",
        bucket_name=bucket,
        client=object(),
        mount_root=str(tmp_path),
    )

    assert paths == ["/obs/phytomni/agent_data/u1/run0/fig1.png"]


def test_obsfs_enumeration_confines_to_requested_tenant_prefix(tmp_path):
    """Enumeration is scoped to output_dir's key, not the bucket mount root.

    A run's output_dir resolves to one tenant-scoped key prefix; the
    recursive walk must return only that run's objects and never a
    sibling tenant's objects living elsewhere under the same bucket."""
    bucket = "phytomni"
    mount_root = tmp_path
    mine = mount_root / bucket / "agent_data" / "user_data" / "ua" / "run0"
    mine.mkdir(parents=True)
    (mine / "mine.png").write_bytes(b"x")
    sibling = mount_root / bucket / "agent_data" / "user_data" / "ub" / "run9"
    sibling.mkdir(parents=True)
    (sibling / "secret.csv").write_text("a,b")

    paths = artifact_listing.list_artifact_paths(
        f"/obs/{bucket}/agent_data/user_data/ua/run0",
        bucket_name=bucket,
        client=object(),
        mount_root=str(mount_root),
    )

    assert paths == ["/obs/phytomni/agent_data/user_data/ua/run0/mine.png"]
    assert all("/ub/" not in path for path in paths)


@pytest.mark.asyncio
async def test_runtime_paths_and_objects_cover_page_and_prefix_edges(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Runtime listing pages stop at limits and reject foreign prefixes."""

    async def run(_profile, operation):
        """Run the supplied operation against a fake client."""
        return operation(object())

    runtime = SimpleNamespace(run=run)

    monkeypatch.setattr(
        artifact_listing,
        "list_object_metadata_page",
        lambda *_args, **_kwargs: (
            [
                artifact_listing.ObsListedObject(
                    "agent_data/u1/other/secret.csv", None
                ),
                artifact_listing.ObsListedObject(
                    "agent_data/u1/run0/result.csv", None
                ),
            ],
            None,
        ),
    )
    monkeypatch.setattr(
        artifact_listing, "object_size", lambda *_args, **_kwargs: 11
    )
    objects = await artifact_listing.list_artifact_objects_with_runtime(
        "/obs/phytomni/agent_data/u1/run0",
        bucket_name="phytomni",
        obs_runtime=runtime,
        mount_root=str(tmp_path),
    )
    assert [(item.relative_path, item.size_bytes) for item in objects] == [
        ("result.csv", 11)
    ]
    with pytest.raises(ValueError, match="positive"):
        await artifact_listing.list_artifact_objects_with_runtime(
            "/obs/phytomni/agent_data/u1/run0",
            bucket_name="phytomni",
            obs_runtime=runtime,
            mount_root=str(tmp_path),
            limit=0,
        )

    pages = iter(
        [
            (["agent_data/u1/run0/a.txt"], "next"),
            (["agent_data/u1/run0/b.txt"], None),
        ]
    )
    monkeypatch.setattr(
        artifact_listing,
        "list_object_keys_page",
        lambda *_args, **_kwargs: next(pages),
    )
    paths = await artifact_listing.list_artifact_paths_with_runtime(
        "/obs/phytomni/agent_data/u1/run0",
        bucket_name="phytomni",
        obs_runtime=runtime,
        mount_root=str(tmp_path),
        limit=2,
    )
    assert paths == [
        "/obs/phytomni/agent_data/u1/run0/a.txt",
        "/obs/phytomni/agent_data/u1/run0/b.txt",
    ]


def test_artifact_key_limit_and_bounded_mount_walk(tmp_path: Path) -> None:
    """Cover unlimited, capped, and nested mounted-file enumeration."""
    extend_keys = getattr(artifact_listing, "_extend_keys_up_to_limit")
    iter_files = getattr(artifact_listing, "_iter_obsfs_files_bounded")
    keys = ["a"]
    assert extend_keys(keys, ["b"], None) is False
    assert keys == ["a", "b"]
    assert extend_keys(keys, ["c", "d"], 3)
    assert keys == ["a", "b", "c"]
    assert extend_keys(keys, ["d"], 3)

    directory = tmp_path / "bucket" / "run"
    (directory / "nested").mkdir(parents=True)
    (directory / "nested" / "value.txt").write_text("value")
    (directory / "skip").mkdir()
    (directory / "skip" / "child.txt").write_text("child")

    bounded = list(iter_files(directory))
    assert sorted(path.name for path in bounded) == ["child.txt", "value.txt"]


def test_sdk_key_pagination_stops_at_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The synchronous SDK key helper consumes markers only to the cap."""
    pages = iter(
        [
            (["agent_data/u1/run0/a.txt"], "next"),
            (["agent_data/u1/run0/b.txt"], None),
        ]
    )
    monkeypatch.setattr(
        artifact_listing,
        "list_object_keys_page",
        lambda *_args, **_kwargs: next(pages),
    )
    list_sdk_keys = getattr(artifact_listing, "_list_sdk_keys")
    keys = list_sdk_keys(
        "phytomni",
        "agent_data/u1/run0",
        access=artifact_listing.ObsAccessOptions(client=object()),
        limit=2,
    )
    assert keys == [
        "agent_data/u1/run0/a.txt",
        "agent_data/u1/run0/b.txt",
    ]


@pytest.mark.asyncio
async def test_runtime_path_listing_uses_mounted_limit(tmp_path: Path) -> None:
    """Runtime path listing keeps the mounted branch and hard cap."""
    directory = tmp_path / "phytomni" / "agent_data" / "u1" / "run0"
    directory.mkdir(parents=True)
    (directory / "a.txt").write_text("a")
    (directory / "b.txt").write_text("b")

    async def run(_profile, operation):
        """Run the supplied operation against a fake client."""
        return operation(object())

    runtime = SimpleNamespace(run=run)

    paths = await artifact_listing.list_artifact_paths_with_runtime(
        "/obs/phytomni/agent_data/u1/run0",
        bucket_name="phytomni",
        obs_runtime=runtime,
        mount_root=str(tmp_path),
        limit=1,
    )
    assert len(paths) == 1


async def test_async_sdk_listing_stops_list_and_heads_at_limit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    """A listing cap stops pagination and object HEADs while walking."""
    runtime = CountingObsRuntime(object())
    pages = [
        (
            [f"agent_data/u1/run0/f{index:03d}.csv" for index in range(3)],
            "next-page",
        ),
        (
            [f"agent_data/u1/run0/f{index:03d}.csv" for index in range(3, 6)],
            None,
        ),
    ]
    seen = {"pages": 0, "heads": 0}

    def fake_list_page(*_args: object, **_kwargs: object):
        seen["pages"] += 1
        keys, marker = pages.pop(0)
        return [
            artifact_listing.ObsListedObject(key, None) for key in keys
        ], marker

    def fake_object_size(_bucket: str, _key: str, **_kwargs: object) -> int:
        seen["heads"] += 1
        return 37

    monkeypatch.setattr(
        artifact_listing,
        "list_object_metadata_page",
        fake_list_page,
    )
    monkeypatch.setattr(artifact_listing, "object_size", fake_object_size)

    objects = await artifact_listing.list_artifact_objects_with_runtime(
        "/obs/phytomni/agent_data/u1/run0",
        bucket_name="phytomni",
        obs_runtime=runtime,
        mount_root=str(tmp_path),
        limit=3,
    )

    assert len(objects) == 3
    assert seen["pages"] == 1
    assert seen["heads"] == 3
    assert runtime.calls == 4


def test_obsfs_object_listing_stops_after_limit(tmp_path) -> None:
    """Mounted listing stops after the requested file cap."""
    bucket = "phytomni"
    mount_root = tmp_path
    run_dir = mount_root / bucket / "agent_data" / "u1" / "run0"
    run_dir.mkdir(parents=True)
    for index in range(5):
        (run_dir / f"f{index}.txt").write_bytes(b"x")

    objects = artifact_listing.list_artifact_objects(
        f"/obs/{bucket}/agent_data/u1/run0",
        bucket_name=bucket,
        mount_root=str(mount_root),
        limit=2,
    )

    assert len(objects) == 2


def test_obsfs_path_listing_stops_after_limit(tmp_path) -> None:
    """Mounted path listing stops after the requested file cap."""
    bucket = "phytomni"
    run_dir = tmp_path / bucket / "agent_data" / "u1" / "run0"
    run_dir.mkdir(parents=True)
    for index in range(4):
        (run_dir / f"f{index}.txt").write_bytes(b"x")

    paths = artifact_listing.list_artifact_paths(
        f"/obs/{bucket}/agent_data/u1/run0",
        bucket_name=bucket,
        mount_root=str(tmp_path),
        limit=2,
    )

    assert len(paths) == 2


async def test_async_obsfs_listing_skips_sdk_when_mount_has_files(
    tmp_path,
) -> None:
    """A mounted output dir is listed without taking an OBS SDK lease."""
    bucket = "phytomni"
    run_dir = tmp_path / bucket / "agent_data" / "u1" / "run0"
    run_dir.mkdir(parents=True)
    (run_dir / "summary.csv").write_bytes(b"x")
    runtime = CountingObsRuntime(object())

    objects = await artifact_listing.list_artifact_objects_with_runtime(
        f"/obs/{bucket}/agent_data/u1/run0",
        bucket_name=bucket,
        obs_runtime=runtime,
        mount_root=str(tmp_path),
        limit=1,
    )
    paths = await artifact_listing.list_artifact_paths_with_runtime(
        f"/obs/{bucket}/agent_data/u1/run0",
        bucket_name=bucket,
        obs_runtime=runtime,
        mount_root=str(tmp_path),
        limit=1,
    )

    assert [item.relative_path for item in objects] == ["summary.csv"]
    assert paths == ["/obs/phytomni/agent_data/u1/run0/summary.csv"]
    assert runtime.calls == 0


def test_sdk_path_listing_stops_pagination_at_limit(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """SDK path listing does not fetch the next page after the cap."""
    pages = [
        (
            ["agent_data/u1/run0/a.txt", "agent_data/u1/run0/b.txt"],
            "next-page",
        ),
        (["agent_data/u1/run0/c.txt"], None),
    ]

    def fake_page(*_args: object, **_kwargs: object):
        return pages.pop(0)

    monkeypatch.setattr(artifact_listing, "list_object_keys_page", fake_page)
    paths = artifact_listing.list_artifact_paths(
        "/obs/phytomni/agent_data/u1/run0",
        bucket_name="phytomni",
        client=object(),
        mount_root=str(tmp_path),
        limit=2,
    )

    assert paths == [
        "/obs/phytomni/agent_data/u1/run0/a.txt",
        "/obs/phytomni/agent_data/u1/run0/b.txt",
    ]
    assert pages == [(["agent_data/u1/run0/c.txt"], None)]
