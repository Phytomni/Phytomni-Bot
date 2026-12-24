# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Table projection specs and alias tables for provenance cutoff export."""

from __future__ import annotations

from typing import Final

__all__ = ["MANUSCRIPT_ALIASES", "TABLE_SPECS"]

TABLE_SPECS: Final[dict[str, str]] = {
    "runs": "created_at, run_id|run_id,status,result_json,created_at,"
    "updated_at,request_id,external_execution_id,execution_id,revision,"
    "submission_id,web_request_id",
    "execution_reservations_v2": "created_at, execution_id|execution_id,"
    "run_id,submission_id,request_id,bot_request_id,web_request_id,status,"
    "admission_state,created_at",
    "execution_events_v2": "execution_id, seq|execution_id,seq,event_type,"
    "status,occurred_at,span_id,attempt,public_payload_json,target_json,"
    "source_idempotency_key",
    "execution_projection_v2": "execution_id|execution_id,latest_seq,"
    "projection_json,updated_at",
    "execution_spans": "execution_id, started_at, span_id|execution_id,"
    "span_id,kind,label_key,status,attempt,started_at,ended_at",
    "execution_operations_v2": "execution_id, created_at, operation_id|"
    "execution_id,operation,state,outcome_json,created_at,updated_at",
    "run_events": "run_id, seq|run_id,seq,idempotency_key,occurred_at,"
    "kind,status,public_payload_json,target_json",
    "run_a2ui_actions": "claimed_at, run_id|run_id,outcome,claimed_at,"
    "completed_at",
    "deep_genome_work_items": "|run_id,execution_id,status,"
    "summary_markdown,summary,updated_at,created_at",
    "call_ledger_entries": "started_at, attempt, call_id|request_id,"
    "web_request_id,execution_id,run_id,call_id,attempt,outcome,error_code,"
    "admission_state,submission_id,started_at",
    "decision_events": "created_at, revision, decision_id|decision_id,"
    "revision,execution_id,run_id,stage,actor,action,submission_id,"
    "request_id,web_request_id,created_at",
    "relay_audit": "created_at, id|id,request_id,created_at,call_id",
}

MANUSCRIPT_ALIASES: Final[tuple[tuple[str, str], ...]] = (
    ("bot_run_id", "run_id"),
    ("attempt_index", "attempt"),
    ("compute_outcome", "compute_status"),
    ("delivery_outcome", "delivery_status"),
    ("cutoff_ts", "cutoff_at"),
)
