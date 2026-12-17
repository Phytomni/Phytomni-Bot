# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: maoyc_0316 (maoyc_0316@163.com)
#         xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Chain the network agent with the deepgenome agent.

Public surface: ChainTop20MissingError, network_to_deep_genome_chain.
The chain runs ``network_analysis`` to completion, downloads the
``<TO_ID>_top20_gene.csv`` artefact from ``construct_network.py``,
parses the 20 gene IDs, and fans them out via ``asyncio.gather``
into ``gene_function``. ``SPECIES_TO_CODE`` mirrors the schema
dict at ``mcp/schemas.py:178-249`` — keep them in sync.
"""

from __future__ import annotations

import asyncio
import csv
import fnmatch
import hashlib
import io
import json
import logging
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from ...config.defaults import DeepGenomeConfig, GeneNetworkConfig
from ...runtime.outbound import ObsProfileName, current_outbound_runtime
from ...storage.downloads import download_obs_file
from ...storage.obs_relay_ops import ObsAccessOptions, list_object_keys_page
from ...storage.obs_storage import (
    normalize_obs_object_key,
    obsfs_path_for,
)
from ...storage.path_policy import RunIdentity
from ..deep_genome.agent import gene_function
from .agent import (
    DEFAULT_TOP20_MAX_ROWS,
    NETWORK_CANDIDATE_SNAPSHOT_FILENAME,
    CandidateSnapshotOptions,
    ManualDecisionContext,
    add_manual_candidate,
    attach_network_snapshot_artifact,
    build_manual_candidate_addition,
    compute_snapshot_sha256,
    first_present,
    manual_addition_decision_event_record,
    network_analysis,
    order_filter_events,
    parse_optional_float,
    parse_optional_int,
    replay_filter_events,
    resolve_canonical_gene_id,
    split_aliases,
)

__all__ = [
    "CandidateSnapshotOptions",
    "ChainTop20MissingError",
    "ManualDecisionContext",
    "SNAPSHOT_SCHEMA_VERSION",
    "SPECIES_TO_CODE",
    "TOP20_GLOB",
    "TOP20_MAX_ROWS",
    "add_manual_candidate",
    "build_candidate_snapshot_from_rows",
    "build_manual_candidate_addition",
    "capture_candidate_snapshot",
    "manual_addition_decision_event_record",
    "network_to_deep_genome_chain",
    "order_filter_events",
    "replay_filter_events",
]

logger = logging.getLogger(__name__)

# Glob pattern matched against files in the network agent's output dir.
# The upstream ``construct_network.py`` script writes a file named
# ``<TO_ID>_top20_gene.csv``; matching the suffix keeps the chain
# robust to TO-id changes.
TOP20_GLOB: Final[str] = "*top20_gene.csv"
TOP20_MAX_ROWS: Final[int] = DEFAULT_TOP20_MAX_ROWS
SNAPSHOT_SCHEMA_VERSION: Final[int] = 1
_PARTIAL_SCOPE_NOTE: Final[str] = (
    "Upstream service returned at most 20 rows without a full-table "
    "indicator; ranks beyond 20 cannot be reconstructed."
)
_FULL_SCOPE_MARKERS: Final[frozenset[str]] = frozenset(
    {"full", "true", "yes", "1"}
)
_PARTIAL_SCOPE_MARKERS: Final[frozenset[str]] = frozenset(
    {"partial", "false", "no", "0"}
)

# Column headers the parser will try, in priority order. Keep this list
# short and conservative — the upstream ``construct_network.py`` script
# is the source of truth; the first matching header wins.
_GENE_ID_HEADER_CANDIDATES: Final[tuple[str, ...]] = (
    "gene_id",
    "GeneID",
    "gene",
    "id",
    "Gene",
)
_ENTITY_ID_HEADER_CANDIDATES: Final[tuple[str, ...]] = (
    "entity_id",
    "raw_gene_id",
    "source_gene_id",
    "input_id",
)
_ALIAS_HEADER_CANDIDATES: Final[tuple[str, ...]] = (
    "alias",
    "aliases",
    "alias_id",
    "alias_ids",
)
_SOURCE_ROW_INDEX_CANDIDATES: Final[tuple[str, ...]] = (
    "source_row_index",
    "row_index",
)
_RAW_RANK_CANDIDATES: Final[tuple[str, ...]] = ("raw_rank", "rank")
_SCORE_CANDIDATES: Final[tuple[str, ...]] = ("score", "weight", "importance")
_EVIDENCE_CANDIDATES: Final[tuple[str, ...]] = (
    "network_evidence",
    "evidence",
)
_DATA_VERSION_CANDIDATES: Final[tuple[str, ...]] = (
    "data_version",
    "version",
)
_SCOPE_CANDIDATES: Final[tuple[str, ...]] = (
    "table_scope",
    "scope_flag",
    "coverage",
    "is_full_table",
)

# Hand-maintained mapping from a Latin species name in lowercase with
# spaces to the three-letter ``species_code`` used across the network /
# deepgenome agents. This is the chain's own Python-entry convenience;
# the MCP schemas expose ``species_code`` directly. Sync source: the
# ``species_code`` descriptions on ``GeneNetworkAgent`` and
# ``DeepGenomeAgent`` in ``mcp/schemas.py``. When those schema
# descriptions gain or remove entries, mirror the change here.
SPECIES_TO_CODE: Final[Mapping[str, str]] = {
    "actinidia chinensis": "ach",
    "ananas comosus": "aco",
    "arabidopsis lyrata": "aly",
    "asparagus officinalis": "aof",
    "aegilops tauschii": "ata",
    "arabidopsis thaliana": "ath",
    "amborella trichopoda": "atr",
    "brachypodium distachyon": "bdi",
    "brassica napus": "bna",
    "brassica oleracea": "bol",
    "brassica rapa": "bra",
    "beta vulgaris": "bvu",
    "capsicum annuum": "can",
    "corylus avellana": "cav",
    "chara braunii": "cbr",
    "coffea canephora": "ccan",
    "citrus clementina": "ccl",
    "citrullus lanatus": "cla",
    "cucumis melo": "cme",
    "chenopodium quinoa": "cqu",
    "chlamydomonas reinhardtii": "cre",
    "cucumis sativus": "csa",
    "daucus carota": "dca",
    "digitaria exilis": "dex",
    "eragrostis curvula": "ecu",
    "eucalyptus grandis": "egr",
    "eutrema salsugineum": "esa",
    "gossypium hirsutum": "ghi",
    "glycine max": "gma",
    "gossypium raimondii": "gra",
    "helianthus annuus": "han",
    "hordeum vulgare": "hvu",
    "lolium perenne": "lpe",
    "lactuca sativa": "lsa",
    "musa acuminata": "mac",
    "manihot esculenta": "mes",
    "marchantia polymorpha": "mpo",
    "medicago truncatula": "mtr",
    "oryza brachyantha": "obr",
    "olea europaea": "oeu",
    "oryza sativa": "osa",
    "panicum hallii": "pha",
    "physcomitrium patens": "ppa",
    "prunus persica": "ppe",
    "pisum sativum": "psa",
    "papaver somniferum": "pso",
    "populus trichocarpa": "ptr",
    "phaseolus vulgaris": "pvu",
    "quercus lobata": "qlo",
    "rosa chinensis": "rch",
    "sorghum bicolor": "sbi",
    "secale cereale": "sce",
    "setaria italica": "sit",
    "solanum lycopersicum": "sly",
    "selaginella moellendorffii": "smo",
    "saccharum spontaneum": "ssp",
    "solanum tuberosum": "stu",
    "setaria viridis": "svi",
    "triticum aestivum": "tae",
    "theobroma cacao": "tca",
    "triticum dicoccoides": "tdi",
    "trifolium pratense": "tpr",
    "triticum turgidum": "ttu",
    "vitis vinifera": "vvi",
    "zea mays": "zma",
}


class ChainTop20MissingError(FileNotFoundError):
    """Raised when the network envelope's output_dir lacks a top20 file.

    Inherits from ``FileNotFoundError`` so callers can handle the
    missing-file case with a single ``except`` block. The network
    ``output_dir`` and the expected filename are interpolated into the
    message so the failure is debuggable from a log line alone.
    """

    def __init__(self, output_dir: str, filename: str, message: str):
        """Initialize the error.

        Args:
            output_dir: Network envelope's output directory.
            filename: Filename that was expected under ``output_dir``.
            message: Human-readable description of the failure.
        """
        self.output_dir = output_dir
        self.filename = filename
        full_message = (
            f"{message} (output_dir={output_dir}, filename={filename})"
        )
        super().__init__(full_message)


def _parse_single_row(
    row_index: int,
    row: Mapping[str, Any],
    opts: CandidateSnapshotOptions,
    position: int,
) -> tuple[dict[str, Any], dict[str, str], str | None, str | None] | None:
    """Parse one non-blank candidate row and its alias/scope metadata."""
    raw_id = str(row.get(opts.gene_id_key) or "").strip()
    if not raw_id:
        return None
    entity_id = first_present(row, _ENTITY_ID_HEADER_CANDIDATES) or raw_id
    canonical_id = resolve_canonical_gene_id(
        row, raw_id, entity_id, opts.alias_map
    )
    aliases: dict[str, str] = {}
    for token in (
        entity_id,
        raw_id,
        *split_aliases(first_present(row, _ALIAS_HEADER_CANDIDATES)),
    ):
        if token != canonical_id:
            aliases[token] = canonical_id
    row_idx = parse_optional_int(
        first_present(row, _SOURCE_ROW_INDEX_CANDIDATES), minimum=0
    )
    rank = parse_optional_int(
        first_present(row, _RAW_RANK_CANDIDATES), minimum=1
    )
    entry = {
        "raw_id": raw_id,
        "source_row_index": row_index if row_idx is None else row_idx,
        "raw_rank": position if rank is None else rank,
        "entity_id": entity_id,
        "gene_id": canonical_id,
        "score": parse_optional_float(first_present(row, _SCORE_CANDIDATES)),
        "network_evidence": first_present(row, _EVIDENCE_CANDIDATES),
    }
    return (
        entry,
        aliases,
        first_present(row, _DATA_VERSION_CANDIDATES),
        first_present(row, _SCOPE_CANDIDATES),
    )


def _parse_candidate_rows(
    rows: Sequence[Mapping[str, Any]],
    opts: CandidateSnapshotOptions,
) -> dict[str, Any]:
    """Parse raw candidate rows and alias maps before applying any cutoff."""
    state: dict[str, Any] = {
        "entries": [],
        "legacy_top_ids": [],
        "alias_dedup_map": {},
        "data_version": (
            opts.data_version.strip() if opts.data_version else None
        ),
        "explicit_full": False,
        "explicit_partial": False,
    }
    for row_index, row in enumerate(rows):
        parsed = _parse_single_row(
            row_index, row, opts, len(state["entries"]) + 1
        )
        if parsed is None:
            continue
        entry, aliases, row_ver, scope_token = parsed
        raw_id = entry.pop("raw_id")
        state["alias_dedup_map"].update(aliases)
        if state["data_version"] is None and row_ver is not None:
            state["data_version"] = row_ver
        if scope_token is not None:
            lowered = scope_token.casefold()
            state["explicit_full"] = (
                state["explicit_full"] or lowered in _FULL_SCOPE_MARKERS
            )
            state["explicit_partial"] = (
                state["explicit_partial"] or lowered in _PARTIAL_SCOPE_MARKERS
            )
        if len(state["legacy_top_ids"]) < opts.max_rows:
            state["legacy_top_ids"].append(raw_id)
        state["entries"].append(entry)
    return state


def _classify_candidates(
    parsed: Mapping[str, Any],
    max_rows: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Build candidate selection rows and ordered filter events."""
    score_counts = Counter(
        e["score"] for e in parsed["entries"] if e["score"] is not None
    )
    raw_candidates: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = [
        {
            "step_seq": idx,
            "stage": "alias_dedup",
            "action": "deduplicate_alias",
            "entity_id": alias_key,
            "gene_id": target_gene,
            "reason": "duplicate_alias",
        }
        for idx, (alias_key, target_gene) in enumerate(
            sorted(parsed["alias_dedup_map"].items()), start=1
        )
    ]
    seen: set[str] = set()
    selected = 0
    for entry in parsed["entries"]:
        score = entry["score"]
        tie_group = (
            f"tie-{score:g}"
            if score is not None and score_counts[score] >= 2
            else None
        )
        if tie_group is not None:
            events.append(
                {
                    "step_seq": len(events) + 1,
                    "stage": "tie_grouping",
                    "action": "mark_tie_group",
                    "gene_id": entry["gene_id"],
                    "entity_id": entry["entity_id"],
                    "tie_group": tie_group,
                    "reason": tie_group,
                }
            )
        gid = entry["gene_id"]
        if gid in seen:
            status, reason, action = (
                "excluded_duplicate_alias",
                "duplicate_alias",
                "exclude",
            )
        elif selected < max_rows:
            seen.add(gid)
            selected += 1
            status, reason, action = "selected_top20", None, "select"
        else:
            seen.add(gid)
            status, reason, action = (
                "excluded_after_cutoff",
                "below_top20_cutoff",
                "exclude",
            )
        events.append(
            {
                "step_seq": len(events) + 1,
                "stage": "top20_cutoff",
                "action": action,
                "gene_id": gid,
                "entity_id": entry["entity_id"],
                "reason": reason,
            }
        )
        raw_candidates.append(
            {
                **entry,
                "tie_group": tie_group,
                "selection_status": status,
                "exclusion_reason": reason,
            }
        )
    return raw_candidates, events, len(events)


def _append_manual_events(
    filter_events: list[dict[str, Any]],
    manual_additions: Sequence[Mapping[str, Any]] | None,
    step_seq: int,
) -> list[dict[str, Any]]:
    """Normalize manual additions and append their filter events."""
    normalized: list[dict[str, Any]] = []
    for offset, item in enumerate(manual_additions or (), start=1):
        manual = build_manual_candidate_addition(
            str(item.get("gene_id") or ""),
            source=str(item.get("source") or ""),
            rationale=str(item.get("rationale") or ""),
            added_at=(
                str(item["added_at"])
                if item.get("added_at") is not None
                else None
            ),
        )
        normalized.append(manual)
        filter_events.append(
            {
                "step_seq": step_seq + offset,
                "stage": "manual_addition",
                "action": "add_manual_candidate",
                "gene_id": manual["gene_id"],
                "entity_id": manual["gene_id"],
                "reason": manual["rationale"],
                "source": manual["source"],
            }
        )
    return normalized


def _resolve_coverage_scope(
    raw_count: int,
    max_rows: int,
    parsed: Mapping[str, Any],
    full_table: bool | None,
) -> tuple[str, str | None]:
    """Return ``(coverage, missing_scope_note)`` without fabricating ranks."""
    if full_table is True or (
        parsed["explicit_full"] and full_table is not False
    ):
        return "full", None
    if full_table is False or parsed["explicit_partial"]:
        return "partial", _PARTIAL_SCOPE_NOTE
    if raw_count > max_rows:
        return "full", None
    return "partial", _PARTIAL_SCOPE_NOTE


def build_candidate_snapshot_from_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    options: CandidateSnapshotOptions | None = None,
) -> dict[str, Any]:
    """Capture a full pre-cutoff candidate snapshot from parsed row dicts."""
    opts = options or CandidateSnapshotOptions()
    parsed = _parse_candidate_rows(rows, opts)
    raw_candidates, events, step_seq = _classify_candidates(
        parsed, opts.max_rows
    )
    manuals = _append_manual_events(events, opts.manual_additions, step_seq)
    coverage, missing_note = _resolve_coverage_scope(
        len(raw_candidates), opts.max_rows, parsed, opts.full_table
    )
    source_digest = opts.source_file_sha256
    if source_digest is None:
        source_bytes = json.dumps(
            [dict(row) for row in rows],
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        source_digest = hashlib.sha256(source_bytes).hexdigest()

    snapshot: dict[str, Any] = {
        "schema_version": SNAPSHOT_SCHEMA_VERSION,
        "coverage": coverage,
        "scope_flag": coverage,
        "data_version": parsed["data_version"],
        "source_file_sha256": source_digest,
        "missing_scope_note": missing_note,
        "alias_dedup_map": parsed["alias_dedup_map"],
        "raw_candidates": raw_candidates,
        "filter_events": events,
        "top20_gene_ids": parsed["legacy_top_ids"],
        "manual_additions": manuals,
    }
    snapshot["snapshot_sha256"] = compute_snapshot_sha256(snapshot)
    return snapshot


def capture_candidate_snapshot(
    csv_path: Path,
    *,
    options: CandidateSnapshotOptions | None = None,
) -> dict[str, Any]:
    """Read a network candidate CSV and build its full pre-cutoff snapshot."""
    opts = options or CandidateSnapshotOptions()
    raw_bytes = csv_path.read_bytes()
    source_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    reader = csv.DictReader(io.StringIO(raw_bytes.decode("utf-8-sig")))
    fieldnames = reader.fieldnames or []
    chosen = next(
        (h for h in _GENE_ID_HEADER_CANDIDATES if h in fieldnames),
        None,
    )
    if chosen is None:
        raise ChainTop20MissingError(
            output_dir=str(csv_path.parent),
            filename=csv_path.name,
            message=(
                "top-20 gene CSV has no recognizable gene-id "
                f"column; headers={list(fieldnames)}"
            ),
        )
    resolved_opts = CandidateSnapshotOptions(
        gene_id_key=chosen,
        source_file_sha256=source_sha256,
        data_version=opts.data_version,
        full_table=opts.full_table,
        alias_map=opts.alias_map,
        manual_additions=opts.manual_additions,
        max_rows=opts.max_rows,
    )
    return build_candidate_snapshot_from_rows(
        list(reader), options=resolved_opts
    )


def _write_snapshot_json(
    snapshot_path: Path, snapshot: Mapping[str, Any]
) -> None:
    """Persist the local pre-cutoff snapshot JSON file."""
    with snapshot_path.open("w", encoding="utf-8") as handle:
        json.dump(
            dict(snapshot),
            handle,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        handle.write("\n")


def _parse_top20_gene_ids(csv_path: Path) -> list[str]:
    """Parse the top-20 CSV file into a list of gene IDs.

    Uses ``utf-8-sig`` encoding to tolerate a BOM that some upstream
    CSV writers prepend. Picks the first matching column header from
    ``_GENE_ID_HEADER_CANDIDATES``; raises ``ChainTop20MissingError``
    when no candidate header is present. Skips blank rows and caps the
    result at ``TOP20_MAX_ROWS`` entries.

    Args:
        csv_path: Local path to the top-20 gene CSV file.

    Returns:
        List of gene IDs in source order, length up to
        ``TOP20_MAX_ROWS``. May be empty if every row is blank.

    Raises:
        ChainTop20MissingError: When the file has no recognizable
            gene-id column.
    """
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        chosen = next(
            (
                header
                for header in _GENE_ID_HEADER_CANDIDATES
                if header in fieldnames
            ),
            None,
        )
        if chosen is None:
            raise ChainTop20MissingError(
                output_dir=str(csv_path.parent),
                filename=csv_path.name,
                message=(
                    "top-20 gene CSV has no recognizable gene-id "
                    f"column; headers={list(fieldnames)}"
                ),
            )
        gene_ids: list[str] = []
        for row in reader:
            if len(gene_ids) >= TOP20_MAX_ROWS:
                break
            value = (row.get(chosen) or "").strip()
            if not value:
                continue
            gene_ids.append(value)
    return gene_ids


_default_parse_top20_gene_ids = _parse_top20_gene_ids


def _prepare_chain_snapshot(
    csv_path: Path,
    scratch_dir: Path,
    manual_additions: Sequence[Mapping[str, Any]] | None,
) -> tuple[list[str], dict[str, Any], Path]:
    """Parse top-20 genes, capture pre-cutoff snapshot, and write it."""
    opts = CandidateSnapshotOptions(manual_additions=manual_additions)
    if _parse_top20_gene_ids is _default_parse_top20_gene_ids:
        snapshot = capture_candidate_snapshot(csv_path, options=opts)
        gene_ids = list(snapshot["top20_gene_ids"])
    else:
        gene_ids = _parse_top20_gene_ids(csv_path)
        if csv_path.is_file():
            snapshot = capture_candidate_snapshot(csv_path, options=opts)
        else:
            snapshot = build_candidate_snapshot_from_rows(
                [{"gene_id": gid} for gid in gene_ids],
                options=opts,
            )
    snapshot_path = scratch_dir / NETWORK_CANDIDATE_SNAPSHOT_FILENAME
    _write_snapshot_json(snapshot_path, snapshot)
    return gene_ids, snapshot, snapshot_path


def _build_top20_object_key(
    output_dir: str, filename: str, bucket_name: str
) -> str:
    """Build the OBS object key for a top20 file under the network dir.

    Args:
        output_dir: Network envelope's output directory (OBS-style
            absolute path such as ``/obs/<bucket>/<prefix>``).
        filename: Filename to append.
        bucket_name: OBS bucket name used by the network config.

    Returns:
        Relative object key that ``download_obs_file`` can resolve.
    """
    prefix = normalize_obs_object_key(output_dir, bucket_name)
    return f"{prefix.rstrip('/')}/{filename}"


def _obsfs_top20_match(output_dir: str, bucket_name: str) -> str | None:
    """Return the first filename matching ``TOP20_GLOB`` under obsfs.

    Args:
        output_dir: Network envelope's output directory.
        bucket_name: OBS bucket name used by the network config.

    Returns:
        The matched filename (basename only), or ``None`` if obsfs
        is not mounted or the directory is empty.
    """
    try:
        local_dir = obsfs_path_for(output_dir, bucket_name)
    except (OSError, ValueError):
        return None
    if not local_dir.is_dir():
        return None
    matches = sorted(local_dir.glob(TOP20_GLOB))
    if not matches:
        return None
    return matches[0].name


async def _find_sdk_top20_object_key(
    output_dir: str,
    bucket_name: str,
    obs_runtime: Any,
) -> str:
    """Return a top-20 key while leasing each SDK list page separately."""
    marker: str | None = None
    try:
        object_prefix = normalize_obs_object_key(output_dir, bucket_name)
        while True:

            def list_page(client: Any) -> tuple[list[str], str | None]:
                """List one page using the runtime-lent OBS client."""
                try:
                    return list_object_keys_page(
                        bucket_name,
                        object_prefix,
                        marker,
                        access=ObsAccessOptions(client=client),
                    )
                except OSError:
                    raise FileNotFoundError("no SDK match") from None

            keys, marker = await obs_runtime.run(
                ObsProfileName.PRIMARY,
                list_page,
            )
            for key in keys:
                basename = key.rsplit("/", 1)[-1]
                if fnmatch.fnmatchcase(basename, TOP20_GLOB):
                    return key
            if marker is None:
                break
    except OSError as exc:
        raise ChainTop20MissingError(
            output_dir=output_dir,
            filename=TOP20_GLOB,
            message=(
                f"no file matching {TOP20_GLOB!r} under network "
                f"output_dir; last error: {exc}"
            ),
        ) from exc
    except ValueError as exc:
        raise ChainTop20MissingError(
            output_dir=output_dir,
            filename=TOP20_GLOB,
            message=(
                f"no file matching {TOP20_GLOB!r} under network "
                f"output_dir; last error: {exc}"
            ),
        ) from exc
    missing = FileNotFoundError("no SDK match")
    raise ChainTop20MissingError(
        output_dir=output_dir,
        filename=TOP20_GLOB,
        message=(
            f"no file matching {TOP20_GLOB!r} under network output_dir; "
            f"last error: {missing}"
        ),
    ) from missing


def _scratch_dir_for(user_id: str | None) -> Path:
    """Return a fresh scratch dir for the chain's top-20 CSV download.

    Args:
        user_id: Optional user identifier for the run identity.

    Returns:
        Path to a newly created scratch directory under the deepgenome
        config's ``DEEPGENOME_OUT`` root. The directory is created on
        disk by this call.
    """
    scratch_root = Path(DeepGenomeConfig().DEEPGENOME_OUT)
    run = RunIdentity.create(user_id=user_id, scope="chain")
    target = scratch_root / run.run_id
    target.mkdir(parents=True, exist_ok=True)
    return target


async def _download_top20_csv(output_dir: str, scratch_dir: Path) -> Path:
    """Download the network agent's top20 gene CSV to the local scratch.

    Locates the file under the network output dir via the obsfs glob
    (with an SDK-listObjects fallback), then calls
    ``download_obs_file`` to materialize a local copy. When obsfs is
    mounted, ``download_obs_file`` returns the obsfs path directly
    with no extra download cost.

    Args:
        output_dir: Network envelope's output directory.
        scratch_dir: Local directory used as the ``server_dir`` for
            the OBS SDK download fallback.

    Returns:
        Local path of the downloaded top20 CSV.

    Raises:
        ChainTop20MissingError: When the file is missing, the OBS
            object key is empty, or the SDK download fails.
    """
    network_config = GeneNetworkConfig()
    basename = _obsfs_top20_match(
        output_dir,
        network_config.BUCKET_NAME,
    )
    if basename is not None:
        object_key = _build_top20_object_key(
            output_dir,
            basename,
            network_config.BUCKET_NAME,
        )
    else:
        obs_runtime = current_outbound_runtime().obs
        if obs_runtime is None:
            raise RuntimeError("OBS runtime is unavailable")
        object_key = await _find_sdk_top20_object_key(
            output_dir,
            network_config.BUCKET_NAME,
            obs_runtime,
        )
    if not object_key:
        raise ChainTop20MissingError(
            output_dir=output_dir,
            filename=TOP20_GLOB,
            message=(
                "network output_dir did not produce a usable OBS " "object key"
            ),
        )
    try:
        local_path = await download_obs_file(
            obs_file=object_key,
            server_dir=str(scratch_dir),
            bucket_name=network_config.BUCKET_NAME,
            part_size=network_config.PART_SIZE,
            task_num=network_config.TASK_NUM,
            max_retries=network_config.MAX_RETRIES,
            max_concurrency=network_config.MAX_CONCURRENCY,
        )
    except OSError as exc:
        raise ChainTop20MissingError(
            output_dir=output_dir,
            filename=TOP20_GLOB,
            message=f"OBS download failed: {exc}",
        ) from exc
    csv_path = Path(local_path)
    if not await asyncio.to_thread(csv_path.is_file):
        raise ChainTop20MissingError(
            output_dir=output_dir,
            filename=TOP20_GLOB,
            message="downloaded path is not a regular file",
        )
    return csv_path


async def network_to_deep_genome_chain(
    species: str,
    to_id: str,
    user_id: str | None = None,
    batch: bool = False,
    *,
    manual_additions: Sequence[Mapping[str, Any]] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run the network analysis, parse top20, dispatch 20 deepgenome runs.

    The function blocks on the network analysis (which in turn blocks
    on the upstream ``construct_network.py`` analyst script), locates
    and downloads the resulting top-20 gene list CSV (matching the
    ``*top20_gene.csv`` glob) to a run-scoped scratch directory, parses
    up to 20 gene IDs, then submits one ``gene_function`` per gene in
    parallel via ``asyncio.gather(..., return_exceptions=True)`` — the
    same gather pattern used by ``agents/review/report.py`` and
    ``agents/knowledge/retrieval.py``.

    Args:
        species: Latin species name in lowercase with spaces (e.g.,
            ``"oryza sativa"``). Must be a key in ``SPECIES_TO_CODE``.
        to_id: Trait Ontology identifier for the target phenotype
            (e.g., ``"TO:0000207"``).
        user_id: Optional user identifier for path / OBS ownership.
        batch: Whether this is a batch submission; forwarded to
            ``network_analysis``.
        **kwargs: Optional keyword overrides forwarded to
            ``network_analysis`` and to each ``gene_function`` call.
            Keys matching the network/deepgenome config field names
            (e.g., ``output_dir``, ``bucket_name``,
            ``deepgenome_data``, ``deepgenome_out``, ``prompt_file``,
            ``user_id``, ``batch``, ``max_poll``, ``max_keys``,
            ``max_concurrency``, ``marker``, ``download_path``,
            through. MCP-handler-only fields (``dialog_id``,
            ``subject_id``, ``need_insight``, ``epic_type``,
            ``database_url``,
            ``workspace_id``) are stripped because this entry is a
            Python-level caller, not an MCP request.

    Returns:
        Dict with keys:
            ``network_envelope`` — submit envelope from
            ``network_analysis`` (contains ``task_id``,
            ``output_dir``, ``network_task``).
            ``top20_csv_path`` — local path of the downloaded CSV.
            ``gene_ids`` — list of gene IDs parsed from the CSV, in
            source order, length up to 20.
            ``deep_genome_envelopes`` — list of per-gene submit
            envelopes or ``Exception`` instances from
            ``asyncio.gather(..., return_exceptions=True)``, in gene
            order. Each envelope contains ``task_id``, ``output_dir``,
            ``compute_resource``; callers can
            ``sum(isinstance(x, Exception) for x in ...)`` to count
            failures.

    Raises:
        ChainTop20MissingError: When the network envelope's
            ``output_dir`` lacks a CSV matching ``*top20_gene.csv``,
            the CSV is unreadable, or the file has no recognizable
            gene-id column.
        KeyError: When ``species`` is not in ``SPECIES_TO_CODE``.
    """
    if species not in SPECIES_TO_CODE:
        raise KeyError(
            f"species {species!r} is not in SPECIES_TO_CODE; "
            "extend the map or use a different entry point."
        )
    forwarded_kwargs = _filter_chain_kwargs(kwargs)
    network_envelope = await network_analysis(
        species_code=SPECIES_TO_CODE[species],
        to_id=to_id,
        user_id=user_id,
        batch=batch,
        **forwarded_kwargs,
    )
    output_dir = (network_envelope.get("network_task") or {}).get(
        "output_dir"
    ) or network_envelope.get("output_dir", "")
    if not output_dir:
        raise ChainTop20MissingError(
            output_dir="",
            filename=TOP20_GLOB,
            message="network envelope did not surface an output_dir",
        )
    scratch_dir = _scratch_dir_for(user_id)
    csv_path = await _download_top20_csv(output_dir, scratch_dir)
    gene_ids, snapshot, snapshot_path = await asyncio.to_thread(
        _prepare_chain_snapshot,
        csv_path,
        scratch_dir,
        manual_additions,
    )
    if not gene_ids:
        logger.warning("network chain parsed 0 gene IDs from %s", csv_path)
    envelopes = (
        list(
            await asyncio.gather(
                *(
                    gene_function(
                        species_code=SPECIES_TO_CODE[species],
                        gene_id=gene_id,
                        user_id=user_id,
                        **forwarded_kwargs,
                    )
                    for gene_id in gene_ids
                ),
                return_exceptions=True,
            )
        )
        if gene_ids
        else []
    )
    return attach_network_snapshot_artifact(
        {
            "network_envelope": network_envelope,
            "top20_csv_path": str(csv_path),
            "gene_ids": gene_ids,
            "deep_genome_envelopes": envelopes,
            "candidate_snapshot": snapshot,
            "candidate_snapshot_path": str(snapshot_path),
        },
        snapshot,
    )


_CHAIN_DROPPED_KWARGS: Final[frozenset[str]] = frozenset(
    {
        "dialog_id",
        "subject_id",
        "need_insight",
        "epic_type",
        "database_url",
        "workspace_id",
    }
)


def _filter_chain_kwargs(kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """Strip MCP-handler-only keys from a kwargs mapping.

    Args:
        kwargs: Caller-supplied keyword arguments.

    Returns:
        New dict with chain-incompatible keys removed; everything else
        (including unknown keys) is forwarded so call-site overrides
        of any field in the agent config field maps still work.
    """
    return {
        key: value
        for key, value in kwargs.items()
        if key not in _CHAIN_DROPPED_KWARGS
    }
