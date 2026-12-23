# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Regression tests for ledger conflict quarantine and connection safety."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest
from tests.unit.genome_execution.conftest import FakeClock
from tests.unit.genome_execution.test_ledger import _make_event as _make_ev

from mcp_server_phytomni.contracts.canonical_json import canonical_sha256
from mcp_server_phytomni.runtime.genome_execution import (
    INTENT_STATUS_CONFIRMED,
    INTENT_STATUS_RELEASED,
    INTENT_STATUS_RESERVED,
    INTENT_STATUS_UNKNOWN,
    GenomeLedger,
    LedgerError,
    LedgerOptions,
    LedgerValidationError,
    LedgerWriteBlockedError,
    SideEffectIntent,
    confirm_intent,
    mark_intent_unknown,
    record,
    release_intent_unstarted,
    reserve_intent,
)
from mcp_server_phytomni.runtime.run_registry import RunRegistry
from mcp_server_phytomni.runtime.task_manager import TaskManager

pytestmark = pytest.mark.unit


def _intent_row(
    token: str, scope: str, key: str, payload: dict[str, Any], now: int
) -> SideEffectIntent:
    return SideEffectIntent(
        token=token,
        intent_key=key,
        owner_id="owner-a",
        scope_id=scope,
        event_key=key,
        side_effect_kind="submit",
        generation=1,
        payload_digest=canonical_sha256(payload),
        status=INTENT_STATUS_RESERVED,
        created_at=now,
        updated_at=now,
    )


def _seed_intent_states(
    ledger: GenomeLedger, now: int
) -> tuple[tuple[str, str, str, str], ...]:
    cases = (
        ("sc-unk", "k-unk", "tok-unk", INTENT_STATUS_UNKNOWN),
        ("sc-conf", "k-conf", "tok-conf", INTENT_STATUS_CONFIRMED),
        ("sc-rel", "k-rel", "tok-rel", INTENT_STATUS_RELEASED),
    )
    with ledger.transaction() as tx:
        for scope, key, token, state in cases:
            ev = _make_ev(
                scope_id=scope,
                event_key=key,
                intent_token=token,
                payload={"v": 1},
                recorded_at=now,
            )
            assert record(tx, ev, expected=0).applied
            if state == INTENT_STATUS_UNKNOWN:
                mark_intent_unknown(tx, token, now=now + 1, reason="ack_lost")
            elif state == INTENT_STATUS_CONFIRMED:
                confirm_intent(tx, token, "job-99", now=now + 1)
            else:
                release_intent_unstarted(
                    tx,
                    token,
                    now=now + 1,
                    proven_unstarted=True,
                    reason="never_started",
                )
    return cases


def test_conflict_quarantine_preserves_unknown_confirmed_and_released(
    tmp_path: Path,
    fake_clock: FakeClock,
) -> None:
    """Conflicting replays must not clobber non-reserved intent states."""
    ledger = GenomeLedger(
        tmp_path / "preserve.db",
        options=LedgerOptions(clock=fake_clock.now_epoch),
    )
    now = fake_clock.now_epoch()
    expectations = _seed_intent_states(ledger, now)
    with ledger.transaction() as tx:
        for scope, key, token, expected_state in expectations:
            bad = _make_ev(
                scope_id=scope,
                event_key=key,
                intent_token=token,
                payload={"v": 2},
                recorded_at=now + 2,
            )
            conflict = record(tx, bad, expected=1)
            assert conflict.quarantined
            assert conflict.intent_status == expected_state

    assert ledger.tokens() == frozenset({"tok-unk"})
    for token, field_name, expected_val in (
        ("tok-unk", "reason", "ack_lost"),
        ("tok-conf", "external_ref", "job-99"),
        ("tok-rel", "reason", "never_started"),
    ):
        found = ledger.get_intent(token)
        assert found is not None and getattr(found, field_name) == expected_val
    with ledger.transaction() as tx:
        assert (
            confirm_intent(tx, "tok-unk", "job-101", now=now + 3).status
            == INTENT_STATUS_CONFIRMED
        )


def test_same_payload_different_meaning_conflicts_quarantine_distinctly(
    tmp_path: Path,
    fake_clock: FakeClock,
) -> None:
    """Identical payload with altered event metadata must quarantine."""
    ledger = GenomeLedger(
        tmp_path / "envelope.db",
        options=LedgerOptions(clock=fake_clock.now_epoch),
    )
    now = fake_clock.now_epoch()
    base_fields: dict[str, Any] = {
        "event_key": "evt-env-1",
        "event_type": "dispatch_requested",
        "side_effect_kind": "platform_submit",
        "intent_token": "tok-env-1",
        "generation": 1,
        "external_ref": "ref-a",
        "payload": {"same": True},
        "recorded_at": now,
    }
    variants: tuple[dict[str, Any], ...] = (
        {"event_type": "other_type"},
        {"side_effect_kind": "other_kind"},
        {"generation": 2},
        {"external_ref": "ref-b"},
        {"intent_token": "tok-env-other"},
    )
    with ledger.transaction() as tx:
        assert record(tx, _make_ev(**base_fields), expected=0).applied
        for idx, patch in enumerate(variants, start=1):
            bad = _make_ev(
                **(base_fields | {"recorded_at": now + idx} | patch)
            )
            res = record(tx, bad, expected=1)
            assert res.quarantined and not res.duplicate
            assert res.reason == "event_metadata_conflict"

    entries = ledger.list_quarantine_entries(
        owner_id="owner-a", scope_id="run-1/child-1"
    )
    assert len(entries) == 5
    assert len({entry.quarantine_id for entry in entries}) == 5


def _assert_prereserved_binding_rules(ledger: GenomeLedger, now: int) -> None:
    base_intent = _intent_row(
        "tok-pre-unk", "sc-pre-unk", "k-pre-unk", {"p": 1}, now
    )
    with ledger.transaction() as tx:
        reserve_intent(tx, base_intent)
        mark_intent_unknown(tx, "tok-pre-unk", now=now + 1, reason="lost")
        attached = record(
            tx,
            _make_ev(
                scope_id="sc-pre-unk",
                event_key="k-pre-unk",
                side_effect_kind="submit",
                intent_token="tok-pre-unk",
                payload={"p": 1},
                recorded_at=now + 2,
            ),
            expected=0,
        )
        assert attached.applied
        assert attached.intent_status == INTENT_STATUS_UNKNOWN
        with pytest.raises(LedgerError) as key_exc:
            reserve_intent(tx, base_intent._replace(token="tok-pre-dup-token"))
        assert key_exc.value.code == "intent_key_collision"
        reserve_intent(
            tx,
            base_intent._replace(
                token="tok-pre-kind",
                scope_id="sc-pre-kind",
                event_key="k-pre-kind",
                intent_key="k-pre-kind",
                side_effect_kind="publish",
            ),
        )
        with pytest.raises(LedgerError) as kind_exc:
            record(
                tx,
                _make_ev(
                    scope_id="sc-pre-kind",
                    event_key="k-pre-kind",
                    side_effect_kind="submit",
                    intent_token="tok-pre-kind",
                    payload={"p": 1},
                    recorded_at=now + 2,
                ),
                expected=0,
            )
        assert kind_exc.value.code == "intent_kind_conflict"
        with pytest.raises(LedgerError) as ev_key_exc:
            record(
                tx,
                _make_ev(
                    scope_id="sc-pre-kind",
                    event_key="k-pre-kind",
                    side_effect_kind="publish",
                    intent_token="tok-other-key",
                    payload={"p": 1},
                    recorded_at=now + 2,
                ),
                expected=0,
            )
        assert ev_key_exc.value.code == "intent_key_collision"


def _assert_reserve_event_and_state_guards(
    ledger: GenomeLedger, now: int
) -> None:
    rel_intent = _intent_row(
        "tok-pre-rel", "sc-pre-rel", "k-pre-rel", {"p": 2}, now
    )
    with ledger.transaction() as tx:
        reserve_intent(tx, rel_intent)
        release_intent_unstarted(
            tx, "tok-pre-rel", now=now + 1, proven_unstarted=True, reason="no"
        )
        with pytest.raises(LedgerError) as st_exc:
            record(
                tx,
                _make_ev(
                    scope_id="sc-pre-rel",
                    event_key="k-pre-rel",
                    side_effect_kind="submit",
                    intent_token="tok-pre-rel",
                    payload={"p": 2},
                    recorded_at=now + 2,
                ),
                expected=0,
            )
        assert st_exc.value.code == "intent_state_conflict"
        no_intent = _make_ev(
            scope_id="sc-ev-only",
            event_key="k-ev-only",
            side_effect_kind=None,
            intent_token=None,
            payload={"p": 3},
            recorded_at=now,
        )
        assert record(tx, no_intent, expected=0).applied
        with pytest.raises(LedgerError) as ev_exc:
            reserve_intent(
                tx,
                rel_intent._replace(
                    token="tok-ev-only",
                    scope_id="sc-ev-only",
                    event_key="k-ev-only",
                    intent_key="k-ev-only",
                    payload_digest=canonical_sha256({"p": 3}),
                ),
            )
        assert ev_exc.value.code == "intent_event_conflict"
        with pytest.raises(LedgerError) as dig_exc:
            reserve_intent(
                tx,
                rel_intent._replace(
                    token="tok-ev-dig",
                    scope_id="sc-ev-only",
                    event_key="k-ev-only",
                    intent_key="k-ev-only",
                ),
            )
        assert dig_exc.value.code == "intent_digest_conflict"
        q_ev = _make_ev(
            scope_id="sc-q", event_key="k-q", payload={"x": 1}, recorded_at=now
        )
        assert record(tx, q_ev, expected=0).applied
        assert record(
            tx,
            _make_ev(
                scope_id="sc-q",
                event_key="k-q",
                payload={"x": 2},
                recorded_at=now + 1,
            ),
            expected=1,
        ).quarantined
        with pytest.raises(LedgerWriteBlockedError) as sq_exc:
            reserve_intent(
                tx,
                rel_intent._replace(
                    token="tok-sq",
                    scope_id="sc-q",
                    event_key="k-q-new",
                    intent_key="k-q-new",
                ),
            )
        assert sq_exc.value.code == "scope_quarantined"


def test_prereserved_intents_key_collisions_and_timestamp_check(
    tmp_path: Path,
    fake_clock: FakeClock,
) -> None:
    """Verify pre-reserved status reporting, key collisions, and checks."""
    ledger = GenomeLedger(
        tmp_path / "prereserved.db",
        options=LedgerOptions(clock=fake_clock.now_epoch),
    )
    now = fake_clock.now_epoch()
    _assert_prereserved_binding_rules(ledger, now)
    _assert_reserve_event_and_state_guards(ledger, now)
    bad_ts = SideEffectIntent(
        "tok-bad-ts",
        "k-bad-ts",
        "owner-a",
        "sc-ts",
        "k-bad-ts",
        "submit",
        1,
        canonical_sha256({"t": 1}),
        INTENT_STATUS_RESERVED,
        now + 10,
        now,
    )
    with (
        pytest.raises(LedgerValidationError) as ts_exc,
        ledger.transaction() as tx,
    ):
        reserve_intent(tx, bad_ts)
    assert ts_exc.value.code == "invalid_intent_timestamp"


def _assert_caller_tx_and_foreign_db_guards(
    ledger: GenomeLedger, db_path: Path, other_path: Path, now: int
) -> None:
    conn = sqlite3.connect(db_path, isolation_level=None)
    try:
        ev = _make_ev(event_key="evt-cancel", recorded_at=now)
        with (
            pytest.raises(KeyboardInterrupt),
            ledger.transaction(connection=conn) as tx,
        ):
            assert record(tx, ev, expected=0).applied
            raise KeyboardInterrupt("stop")
        assert not conn.in_transaction
        assert ledger.get_aggregate_version("owner-a", "run-1/child-1") == 0
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            "INSERT INTO ge_schema_meta (meta_key, meta_value, updated_at) "
            "VALUES ('outer_tx', 'kept', ?)",
            (now,),
        )
        with (
            pytest.raises(LedgerError) as nested_exc,
            ledger.transaction(connection=conn),
        ):
            pass
        assert nested_exc.value.code == "nested_transaction_unsupported"
        assert conn.in_transaction
        conn.execute("COMMIT")
        assert conn.execute(
            "SELECT meta_value FROM ge_schema_meta "
            "WHERE meta_key = 'outer_tx'"
        ).fetchone() == ("kept",)
    finally:
        conn.close()

    for target in (other_path, ":memory:"):
        wrong = sqlite3.connect(target, isolation_level=None)
        try:
            with (
                pytest.raises(LedgerWriteBlockedError) as db_exc,
                ledger.transaction(connection=wrong),
            ):
                pass
            assert db_exc.value.code == "connection_db_mismatch"
        finally:
            wrong.close()


def test_caller_connection_safety_caching_and_memory_bridge(
    tmp_path: Path,
    fake_clock: FakeClock,
) -> None:
    """Rollback on BaseException, guard nested/foreign conns, cache ledger."""
    db_path = tmp_path / "conn_safe.db"
    ledger = GenomeLedger(
        db_path, options=LedgerOptions(clock=fake_clock.now_epoch)
    )
    _assert_caller_tx_and_foreign_db_guards(
        ledger, db_path, tmp_path / "other.db", fake_clock.now_epoch()
    )
    assert not TaskManager(":memory:").shares_database_with(":memory:")
    init_calls = 0
    orig_init = GenomeLedger.initialize

    def count_init(self: GenomeLedger) -> None:
        nonlocal init_calls
        init_calls += 1
        orig_init(self)

    reg = RunRegistry(str(tmp_path / "cached_reg.db"))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(GenomeLedger, "initialize", count_init)
        cached = reg.genome_ledger()
        assert reg.genome_ledger() is cached
        with reg.genome_transaction():
            pass
        assert reg.genome_ledger(writer_id="w2").writer_id == "w2"
    assert init_calls == 1
