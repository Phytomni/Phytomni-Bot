# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""C5 drift guards, consistent checkpoint recovery, and dual-host handover.

Provides the public recovery surface for version/pause-order checks across all
five holder boundaries, SQLite-backup-backed recovery snapshots, pre-recovery
verification without blind re-dispatch, dual-host mutual exclusion, and
single-continuation graph checkpoint restarts.
"""

from __future__ import annotations

from ._recovery_backup import (
    IntegrityOptions,
    SnapshotBackupOptions,
    backup_sqlite_consistent,
    backup_workspace_consistent,
    create_consistent_recovery_snapshot,
    is_c5_exchange_pack,
    quiesce_workspace_and_reconcile,
    scan_backup_directory_safety,
    verify_material_manifest_on_disk,
    verify_sqlite_integrity,
)
from ._recovery_graph import (
    FreezeGraphOptions,
    VerifyGraphOptions,
    compute_graph_digest,
    freeze_graph_checkpoint,
    resume_graph_once,
    verify_graph_checkpoint_for_resume,
)
from ._recovery_guard import (
    HolderBoundaryOptions,
    check_holder_boundary,
    check_holder_may_send,
    validate_new_version_batch,
)
from ._recovery_handover import handover
from ._recovery_types import (
    HOLDER_BOUNDARIES,
    RECOVERY_PROTOCOL_VERSION,
    RECOVERY_SNAPSHOT_KIND,
    UNIT_RECOVERY_ACTIONS,
    VERSION_LOCK_FIELDS,
    PauseOrderOptions,
    RecoveryRow,
    RecoveryRows,
)
from ._recovery_units import resume_units

__all__ = [
    "HOLDER_BOUNDARIES",
    "RECOVERY_PROTOCOL_VERSION",
    "RECOVERY_SNAPSHOT_KIND",
    "UNIT_RECOVERY_ACTIONS",
    "VERSION_LOCK_FIELDS",
    "FreezeGraphOptions",
    "HolderBoundaryOptions",
    "IntegrityOptions",
    "PauseOrderOptions",
    "RecoveryRow",
    "RecoveryRows",
    "SnapshotBackupOptions",
    "VerifyGraphOptions",
    "backup_sqlite_consistent",
    "backup_workspace_consistent",
    "check_holder_boundary",
    "check_holder_may_send",
    "compute_graph_digest",
    "create_consistent_recovery_snapshot",
    "freeze_graph_checkpoint",
    "handover",
    "is_c5_exchange_pack",
    "quiesce_workspace_and_reconcile",
    "resume_graph_once",
    "resume_units",
    "scan_backup_directory_safety",
    "validate_new_version_batch",
    "verify_graph_checkpoint_for_resume",
    "verify_material_manifest_on_disk",
    "verify_sqlite_integrity",
]
