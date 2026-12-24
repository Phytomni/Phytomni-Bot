# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Shared synthetic fixtures for D04/D05 dispatch and exit-obligation tests."""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

from tests.unit.genome_execution.conftest import FakeClock
from tests.unit.genome_execution.test_resources import (
    _add_parent,
    _policy,
    _proof,
    _ProofArgs,
)

from mcp_server_phytomni.contracts.canonical_json import canonical_sha256
from mcp_server_phytomni.contracts.genome_execution import (
    Policy,
    RetryController,
)
from mcp_server_phytomni.runtime.genome_execution import (
    GenomeLedger,
    LedgerOptions,
    Permit,
    Proof,
    get_parent,
)
from mcp_server_phytomni.runtime.genome_execution.dispatch import (
    BotControllerProof,
    Dispatch,
    DispatchClaimOptions,
    NativeControllerProof,
    claim,
    settle_dispatch_exit,
)
from mcp_server_phytomni.runtime.genome_execution.records import Tx
from mcp_server_phytomni.runtime.genome_execution.resources import (
    CATEGORY_INITIAL,
    CATEGORY_UPGRADE,
    BottleneckEvidence,
    Cause,
    Child,
    ReserveOptions,
    ResourceTierSpec,
    Ticket,
    reserve,
)
from mcp_server_phytomni.storage.path_policy import StartKey

SMALL = ResourceTierSpec("small", "ecs.c6.large", 2.0, 8.0, 40.0)
MEDIUM = ResourceTierSpec("medium", "ecs.c6.xlarge", 4.0, 16.0, 80.0)
LARGE = ResourceTierSpec("large", "ecs.r6.2xlarge", 8.0, 64.0, 200.0)
CATALOG = (SMALL, MEDIUM, LARGE)
APP_IDS = {
    "small": "app-small-v1",
    "medium": "app-medium-v1",
    "large": "app-large-v1",
}
NATIVE_OK = NativeControllerProof(
    prestart_new_workspace=True,
    single_writer=True,
    categorized_accounting=True,
    pause_on_correction=True,
    stop_control=True,
    recreate_control=True,
)
BOT_INITIAL = BotControllerProof(native_auto_retry_disabled=True)
BOT_RETRY_OK = BotControllerProof(
    native_auto_retry_disabled=True,
    prior_jobs_exited=True,
    prior_writers_exited=True,
    prior_recreates_disabled=True,
    prior_writebacks_flushed=True,
)


class DispatchEnv(NamedTuple):
    """Test ledger path, clock, and accepted parent C1 identities."""

    db_path: Path
    clock: FakeClock
    parent_id: str
    run_id: str
    policy: Policy
    submission_id: str
    attempt_index: int
    execution_id: str


class ProofSpec(NamedTuple):
    """Compact specification for synthesizing a valid prebind proof."""

    run_id: str
    child_id: str
    tier: str
    attempt_seq: int
    generation: int
    now: int
    dispatch_key: str
    owner_id: str = "owner-a"
    retry_controller: str = RetryController.BOT_EXCLUSIVE_NATIVE_OFF.value
    native_auto_retry_disabled: bool = True


class InitialSpec(NamedTuple):
    """Parameters for reserving an initial child ticket and permit."""

    child_id: str = "child-1"
    tier: ResourceTierSpec = SMALL
    dispatch_key: str = "disp-c1-a1-g1"
    controller: str = RetryController.BOT_EXCLUSIVE_NATIVE_OFF.value
    native_off: bool = True


class RetrySpec(NamedTuple):
    """Parameters for reserving a retry child ticket and permit."""

    child_id: str = "child-1"
    attempt_seq: int = 2
    generation: int = 2
    category: str = CATEGORY_UPGRADE
    tier: ResourceTierSpec = MEDIUM
    dispatch_key: str = "disp-c1-a2-g2"
    previous_terminated: bool = True


def open_ledger(db_path: Path, clock: FakeClock) -> GenomeLedger:
    """Open an authoritative SQLite ledger backed by ``clock``."""
    return GenomeLedger(
        db_path,
        writer_id="writer-1",
        options=LedgerOptions(clock=clock.now_epoch),
    )


def default_policy() -> Policy:
    """Return a valid locked policy for dispatch tests."""
    return _policy()


def new_env(tmp_path: Path, req_key: str = "req-1") -> DispatchEnv:
    """Create a fresh SQLite ledger with one accepted, locked parent."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "dispatch.sqlite"
    clock = FakeClock()
    ledger = open_ledger(db_path, clock)
    pol = default_policy()
    parent_id, run_id = _add_parent(ledger, pol, req_key, lock=True)
    with ledger.transaction(readonly=True) as tx:
        parent = get_parent(tx, parent_id, "owner-a")
    assert parent is not None
    return DispatchEnv(
        db_path,
        clock,
        parent.id,
        run_id,
        pol,
        parent.submission_id,
        parent.attempt_index,
        parent.execution_id,
    )


def make_start_proof(spec: ProofSpec) -> tuple[StartKey, Proof]:
    """Mint one valid StartKey and attested Proof matching ``spec``."""
    base_proof = _proof(
        _ProofArgs(
            run_id=spec.run_id,
            child_id=spec.child_id,
            tier=spec.tier,
            generation=spec.generation,
            now=spec.now,
            owner_id=spec.owner_id,
            retry_controller=spec.retry_controller,
            native_auto_retry_disabled=spec.native_auto_retry_disabled,
        )
    )
    assert base_proof.ok is True and base_proof.prebind is not None
    start = base_proof.prebind.start
    return start, base_proof


def make_permit(
    start: StartKey, proof: Proof, now: int, *, ttl: int = 300
) -> Permit:
    """Build an allowed ``Permit`` aligned with ``start`` and ``proof``."""
    assert proof.prebind is not None
    return Permit(
        allowed=True,
        permit_id=f"prm-{start.dispatch_key}",
        contract_name="genome-execution",
        contract_generation=1,
        start=start,
        binding_digest=proof.prebind.binding_digest,
        prebind_digest=proof.prebind.digest(),
        view_digest=canonical_sha256({"start": start.dispatch_key}),
        generation=start.generation,
        supervision_mode="native_only",
        storage_enforcement_mode="per_execution_scoped_grant",
        expires_at=now + ttl,
        rejection_reasons=(),
        digest=canonical_sha256({"permit": start.dispatch_key}),
    )


def reserve_initial(
    env: DispatchEnv,
    ledger: GenomeLedger,
    spec: InitialSpec | None = None,
) -> tuple[StartKey, Ticket, Permit]:
    """Reserve one initial child ticket and matching permit."""
    cfg = spec or InitialSpec()
    start, proof = make_start_proof(
        ProofSpec(
            run_id=env.run_id,
            child_id=cfg.child_id,
            tier=cfg.tier.tier_name,
            attempt_seq=1,
            generation=1,
            now=env.clock.now_epoch(),
            dispatch_key=cfg.dispatch_key,
            retry_controller=cfg.controller,
            native_auto_retry_disabled=cfg.native_off,
        )
    )
    child = Child(
        "owner-a",
        env.parent_id,
        cfg.child_id,
        "rnaseq",
        "env-v1",
        cfg.tier.tier_name,
    )
    cause = Cause(
        CATEGORY_INITIAL, f"req-{cfg.dispatch_key}", target_tier=cfg.tier
    )
    with ledger.transaction() as tx:
        ticket = reserve(
            tx,
            child,
            cause,
            proof,
            options=ReserveOptions(catalog=CATALOG, policy=env.policy),
        )
    assert ticket.allowed is True
    return start, ticket, make_permit(start, proof, env.clock.now_epoch())


def reserve_retry(
    env: DispatchEnv,
    ledger: GenomeLedger,
    spec: RetrySpec | None = None,
) -> tuple[StartKey, Ticket, Permit]:
    """Reserve one retry child ticket and matching permit."""
    cfg = spec or RetrySpec()
    start, proof = make_start_proof(
        ProofSpec(
            run_id=env.run_id,
            child_id=cfg.child_id,
            tier=cfg.tier.tier_name,
            attempt_seq=cfg.attempt_seq,
            generation=cfg.generation,
            now=env.clock.now_epoch(),
            dispatch_key=cfg.dispatch_key,
        )
    )
    child = Child(
        "owner-a",
        env.parent_id,
        cfg.child_id,
        "rnaseq",
        "env-v1",
        cfg.tier.tier_name,
        generation=cfg.generation,
    )
    bottleneck = (
        BottleneckEvidence("platform_oom_kill", "memory", verified=True)
        if cfg.category == CATEGORY_UPGRADE
        else BottleneckEvidence(
            "platform_node_evicted", "infrastructure", verified=True
        )
    )
    cause = Cause(
        cfg.category,
        f"req-{cfg.dispatch_key}",
        target_tier=cfg.tier,
        bottleneck=bottleneck,
        previous_terminated=cfg.previous_terminated,
        native_auto_retry_disabled=True,
    )
    with ledger.transaction() as tx:
        ticket = reserve(
            tx,
            child,
            cause,
            proof,
            options=ReserveOptions(catalog=CATALOG, policy=env.policy),
        )
    assert ticket.allowed is True
    return start, ticket, make_permit(start, proof, env.clock.now_epoch())


def claim_bot(
    tx: Tx,
    bundle: tuple[StartKey, Ticket, Permit],
    *,
    proof: BotControllerProof = BOT_INITIAL,
) -> Dispatch:
    """Invoke ``claim`` in Bot mode for one ``(start, ticket, permit)``."""
    start, ticket, permit = bundle
    return claim(
        tx,
        ticket,
        permit,
        options=DispatchClaimOptions(start_key=start, bot_proof=proof),
    )


def settle_clean(tx: Tx, dispatch_key: str) -> Dispatch:
    """Settle a dispatch with all three exit/flush confirmations set True."""
    return settle_dispatch_exit(
        tx,
        dispatch_key,
        writer_exited=True,
        recreate_disabled=True,
        writeback_flushed=True,
    )
