# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Public API for service statistics, target ordering, and cutoff outcomes."""

from __future__ import annotations

from ._outcomes_classify import classify
from ._outcomes_models import (
    C1C2Alignment,
    C1ExecutionRecord,
    C2DeliveryRecord,
    CutoffSnapshot,
    DeliveryFacts,
    LinkedLateDelivery,
    Outcome,
    OutcomesError,
    SnapshotComparison,
    SnapshotEntry,
    SnapshotTransition,
    TargetOrderingDecision,
    TargetOrderingEvent,
    TargetReadback,
    ThreePartyVerification,
    validate_cutoff,
    validate_target,
)
from ._outcomes_snapshots import (
    build_cutoff_snapshot,
    collect_genome_outcomes_from_conn,
    compare_cutoff_snapshots,
    compute_snapshot_digest,
    export_genome_outcomes_jsonl,
    load_cutoff_snapshot_jsonl,
    snapshot_comparison_to_dict,
    snapshot_to_dicts,
    verify_three_party_snapshots,
)
from ._outcomes_target import (
    arbitrate_target_delivery,
    build_c1_execution_record,
    build_c2_delivery_record,
    next_delivery_index,
    verify_c1_c2_alignment,
)

__all__ = [
    "classify",
    "arbitrate_target_delivery",
    "next_delivery_index",
    "verify_c1_c2_alignment",
    "build_c1_execution_record",
    "build_c2_delivery_record",
    "build_cutoff_snapshot",
    "compare_cutoff_snapshots",
    "compute_snapshot_digest",
    "verify_three_party_snapshots",
    "collect_genome_outcomes_from_conn",
    "export_genome_outcomes_jsonl",
    "load_cutoff_snapshot_jsonl",
    "snapshot_comparison_to_dict",
    "snapshot_to_dicts",
    "validate_cutoff",
    "validate_target",
    "DeliveryFacts",
    "Outcome",
    "OutcomesError",
    "LinkedLateDelivery",
    "TargetReadback",
    "TargetOrderingEvent",
    "TargetOrderingDecision",
    "C1ExecutionRecord",
    "C2DeliveryRecord",
    "C1C2Alignment",
    "CutoffSnapshot",
    "SnapshotEntry",
    "SnapshotTransition",
    "SnapshotComparison",
    "ThreePartyVerification",
]
