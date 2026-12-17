# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Knowledge agent with retrieval and RAG-based synthesis.

Classes: KnowledgeAgent. The ``KnowledgeAgentState`` symbol is now
defined in :mod:`.state` and re-exported here for back compatibility.
Functions: multi_retrieve, multi_retrieve_generate, rerank, retrieve,
    retrieve_generate.
"""

import html
import re
from collections.abc import Mapping, Sequence
from contextvars import ContextVar, Token
from typing import Any, Literal

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from ...common.css import CssRole
from ...common.docs import (
    format_retrieved_doc_context,
    format_upload_context,
)
from ...common.http import JsonPostRetry
from ...common.prompts import get_prompt
from ...common.reasoning_content import normalize_chat_completion_dict
from ...common.responses import message_content, parse_follow_up_questions
from ...config.defaults import KnowledgeConfig
from ...config.overrides import (
    CHAT_COMPLETION_CONFIG_FIELD_MAP,
    OBS_TRANSFER_CONFIG_FIELD_MAP,
    RETRIEVAL_CONFIG_FIELD_MAP,
    RETRY_CONFIG_FIELD_MAP,
    copy_config_with_overrides,
    copy_sensitive_config_with_overrides,
)
from ...config.settings import SensitiveConfig, get_sensitive_config
from ...graphs.chat_adapters import build_chat_input, build_chat_kwargs_for
from ...mcp.formatting.cited import verify_claim_evidence_post_hoc
from ...mcp.formatting.models import replace_claim_evidence_artifact
from ...mcp.progress_events import emit_progress
from ...runtime.agent_registry import (
    agent_fingerprint_values,
    get_cached_agent,
)
from ...runtime.langgraph_runner import (
    ainvoke_graph,
    ensure_checkpointer,
    make_async_router,
)
from ...runtime.locale import SupportedLocale
from ...runtime.memory import MemoryGraphContext
from ...storage.downloads import download_list_convert
from ..chat.service import phyto_chat
from ..shared.chat_subgraph import (
    make_chat_after_router,
    mount_chat_node,
)
from ..shared.conversation_messages import normalize_conversation_messages
from ..shared.intermediate_state import merge_intermediate_state
from ..shared.memory_context import memory_context_for_graph
from ..shared.options import resolve_agent_locale
from ..shared.rice_gene_ids import normalize_rice_gene_id, resolve_many
from .retrieval import retrieve
from .retrieval_result import (
    RetrievalProtocolError,
    require_retrieval_result,
    retrieval_unavailable_error,
)
from .state import (
    KnowledgeAgentState,
    KnowledgeInput,
    KnowledgeOutput,
    KnowledgeState,
)

KNOWLEDGE_CONFIG = KnowledgeConfig()
RETRIEVE_CACHE_TTL = 300
_private_conversation_messages: ContextVar[tuple[dict[str, str], ...]] = (
    ContextVar("knowledge_private_conversation_messages", default=())
)
_RICE_ID_SCAN_RE = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"(LOC_Os\d{2}g\d{5,7}(?:\.\d+)?|Os\d{2}g\d{7}(?:\.\d+)?)"
    r"(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
_REF_HEADING_RE = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:references?|bibliography|参考文献)\s*[:：]?\s*$",
    re.IGNORECASE,
)
_REF_LINE_RE = re.compile(r"^\s*\[\d+\]\s+\S")
_SEP_CELL_RE = re.compile(r"^:?-{3,}:?$")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]+")
_SYM_BEFORE_RE = re.compile(
    r"(?<![A-Za-z0-9_-])[*`]*([A-Za-z][A-Za-z0-9_-]{1,19})[*`]*\s*\(\s*[*`]*"
    r"(LOC_Os\d{2}g\d{5,7}(?:\.\d+)?|Os\d{2}g\d{7}(?:\.\d+)?)"
    r"[*`]*(?:\s*[,;/)]|\s*\))",
    re.IGNORECASE,
)
_SYM_AFTER_RE = re.compile(
    r"[*`]*(LOC_Os\d{2}g\d{5,7}(?:\.\d+)?|Os\d{2}g\d{7}(?:\.\d+)?)[*`]*"
    r"\s*\(\s*[*`]*([A-Za-z][A-Za-z0-9_-]{1,19})[*`]*\s*\)",
    re.IGNORECASE,
)
_SYM_STOP = frozenset(
    {
        "chr",
        "dna",
        "fig",
        "figure",
        "gene",
        "genes",
        "id",
        "ids",
        "locus",
        "mrna",
        "msu",
        "oryza",
        "rap",
        "rgap",
        "rice",
        "rna",
        "see",
        "table",
    }
)


def _escape_md_cell(value: str) -> str:
    cleaned = _CONTROL_CHARS_RE.sub(" ", value).strip()
    if not cleaned:
        return "-"
    return html.escape(cleaned, quote=False).replace("|", "\\|")


def _md_cells(line: str) -> list[str] | None:
    stripped = line.strip()
    if "|" not in stripped:
        return None
    cells = [cell.strip() for cell in stripped.strip("|").split("|")]
    return cells if len(cells) >= 2 else None


def _find_dual_id_table(
    lines: list[str],
) -> tuple[int, tuple[int | None, int, int, int | None], set[str]] | None:
    idx = 0
    while idx + 1 < len(lines):
        hdr, sep = _md_cells(lines[idx]), _md_cells(lines[idx + 1])
        if (
            not hdr
            or not sep
            or len(hdr) != len(sep)
            or not all(_SEP_CELL_RE.fullmatch(cell) for cell in sep)
        ):
            idx += 1
            continue
        rap = next(
            (
                i
                for i, h in enumerate(hdr)
                if re.search(r"rap[-_ ]?db|rap_id", h, re.I)
            ),
            None,
        )
        msu = next(
            (i for i, h in enumerate(hdr) if re.search(r"rgap|msu", h, re.I)),
            None,
        )
        sym = next(
            (
                i
                for i, h in enumerate(hdr)
                if re.search(r"\bsymbol\b", h, re.I)
            ),
            None,
        )
        sts = next(
            (
                i
                for i, h in enumerate(hdr)
                if re.search(r"\b(?:mapping[_\s]*)?status\b", h, re.I)
            ),
            None,
        )
        end, covered = idx + 2, set()
        while end < len(lines) and _md_cells(lines[end]) is not None:
            if rap is not None and msu is not None and rap != msu:
                for match in _RICE_ID_SCAN_RE.finditer(lines[end]):
                    covered.add(
                        normalize_rice_gene_id(match.group(1)).casefold()
                    )
            end += 1
        if rap is not None and msu is not None and rap != msu:
            return end, (sym, rap, msu, sts), covered
        idx = end
    return None


def _extract_rice_mentions(body: str) -> tuple[list[str], dict[str, str]]:
    ordered: list[str] = []
    seen: set[str] = set()
    symbols: dict[str, str] = {}
    for line in body.splitlines():
        if _REF_LINE_RE.match(line):
            continue
        for match in _RICE_ID_SCAN_RE.finditer(line):
            norm = normalize_rice_gene_id(match.group(1))
            if (key := norm.casefold()) not in seen:
                seen.add(key)
                ordered.append(norm)
        for pat, s_idx, g_idx in (
            (_SYM_BEFORE_RE, 1, 2),
            (_SYM_AFTER_RE, 2, 1),
        ):
            for match in pat.finditer(line):
                sym = match.group(s_idx)
                if (
                    _RICE_ID_SCAN_RE.fullmatch(sym) is None
                    and sym.casefold() not in _SYM_STOP
                    and not re.fullmatch(r"chr\d+", sym, re.I)
                    and any(ch.isupper() or ch.isdigit() for ch in sym)
                ):
                    symbols.setdefault(
                        normalize_rice_gene_id(match.group(g_idx)).casefold(),
                        sym,
                    )
    return ordered, symbols


def _build_dual_id_rows(
    rows: Sequence[Any], symbols: Mapping[str, str]
) -> list[tuple[str, str, str, str]]:
    seen_pairs: set[tuple[tuple[str, ...], tuple[str, ...]]] = set()
    out: list[tuple[str, str, str, str]] = []
    for row in rows:
        pair = (row.rap_db_ids, row.rgap_msu_ids)
        if row.mapping_status == "matched" and all(pair):
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
        sym = next(
            (
                symbols[k]
                for cand in (row.input_id, *row.rap_db_ids, *row.rgap_msu_ids)
                if (k := cand.casefold()) in symbols
            ),
            "",
        )
        out.append(
            (
                _escape_md_cell(sym),
                _escape_md_cell("; ".join(row.rap_db_ids)),
                _escape_md_cell("; ".join(row.rgap_msu_ids)),
                _escape_md_cell(row.mapping_status),
            )
        )
    return out


def _format_existing_row(
    cols: tuple[int | None, int, int, int | None],
    col_n: int,
    cells_tuple: tuple[str, str, str, str],
) -> str:
    sym_c, rap_c, msu_c, sts_c = cols
    cells = ["-"] * col_n
    if sym_c is not None and sym_c < col_n:
        cells[sym_c] = cells_tuple[0]
    cells[rap_c], cells[msu_c] = cells_tuple[1], cells_tuple[2]
    if sts_c is not None and sts_c < col_n:
        cells[sts_c] = cells_tuple[3]
    return "| " + " | ".join(cells) + " |"


def _append_dual_id_markdown(
    content: str,
    body: str,
    refs_tail: str,
    existing: (
        tuple[int, tuple[int | None, int, int, int | None], set[str]] | None
    ),
    rows: Sequence[tuple[str, str, str, str]],
) -> str:
    if not rows:
        return content
    if existing is not None:
        end_line, cols, _ = existing
        lines = body.splitlines()
        col_n = len(_md_cells(lines[end_line - 1]) or ())
        added = [_format_existing_row(cols, col_n, row) for row in rows]
        merged = "\n".join(
            lines[:end_line] + added + lines[slice(end_line, None)]
        )
        if refs_tail:
            return f"{merged.rstrip()}\n\n{refs_tail.lstrip()}"
        return merged + ("\n" if content.endswith("\n") else "")
    table = "\n".join(
        [
            "| Symbol | RAP-DB ID | RGAP/MSU ID | Mapping Status |",
            "| --- | --- | --- | --- |",
            *(f"| {s} | {r} | {m} | {st} |" for s, r, m, st in rows),
        ]
    )
    if refs_tail:
        return f"{body.rstrip()}\n\n{table}\n\n{refs_tail.lstrip()}"
    return f"{body.rstrip()}\n\n{table}\n"


KNOWLEDGE_CONFIG_FIELD_MAP = {
    **RETRIEVAL_CONFIG_FIELD_MAP,
    **CHAT_COMPLETION_CONFIG_FIELD_MAP,
    **OBS_TRANSFER_CONFIG_FIELD_MAP,
    **RETRY_CONFIG_FIELD_MAP,
}
KNOWLEDGE_SENSITIVE_FIELD_MAP = {
    "base_url": "BASE_URL",
    "model": "MODEL_ID",
}
KNOWLEDGE_SECRET_FIELD_MAP = {
    "api_key": "API_KEY",
    "css_password": "CSS_PASSWORD",
    "access_key_id": "ACCESS_KEY_ID",
    "secret_access_key": "SECRET_ACCESS_KEY",
}
__all__ = [
    "KnowledgeAgent",
    "knowledge_stream_target",
    "multi_retrieve_generate",
    "retrieve",
    "retrieve_generate",
]


def _set_private_conversation_messages(
    conversation_messages: list[dict[str, str]],
) -> Token[tuple[dict[str, str], ...]]:
    """Bind request-local private native-role history for one arun call."""
    return _private_conversation_messages.set(tuple(conversation_messages))


def _reset_private_conversation_messages(
    token: Token[tuple[dict[str, str], ...]],
) -> None:
    """Restore the previous request-local KnowledgeAgent history binding."""
    _private_conversation_messages.reset(token)


def _private_history_for_state(
    state: KnowledgeAgentState,
) -> list[dict[str, str]]:
    """Read private history from state first, then request-local fallback."""
    history = state.get("conversation_messages")
    if history:
        return list(history)
    return list(_private_conversation_messages.get())


class KnowledgeAgent:
    """LangGraph-based agent for knowledge retrieval and RAG synthesis.

    Splits generate and follow-up calls into prep/post pairs surrounding
    a shared ``chat`` node so LangGraph xray renders the chat subgraph.

    Args:
        checkpointer: Optional checkpointer for graph persistence.
        knowledge_config: Knowledge retrieval and generation config.
        sensitive_config: Optional sensitive credentials config.
    """

    def __init__(
        self,
        checkpointer: BaseCheckpointSaver | None = None,
        knowledge_config=KNOWLEDGE_CONFIG,
        sensitive_config: SensitiveConfig | None = None,
    ):
        """Initialize the KnowledgeAgent and build the graph."""
        self.knowledge_config = knowledge_config
        self.sensitive_config = sensitive_config or get_sensitive_config()
        self.checkpointer = ensure_checkpointer(checkpointer)
        self.app = self._build_graph()

    def _build_graph(self):
        """Build and compile the LangGraph StateGraph workflow."""
        workflow = StateGraph(
            state_schema=KnowledgeState,
            context_schema=MemoryGraphContext,
            input_schema=KnowledgeInput,
            output_schema=KnowledgeOutput,
        )
        workflow.add_node("process_files_node", self.process_files_node)
        workflow.add_node("retrieve_node", self.retrieve_node)
        workflow.add_node("generate_prep_node", self.generate_prep_node)
        workflow.add_node("generate_post_node", self.generate_post_node)
        workflow.add_node("follow_up_prep_node", self.follow_up_prep_node)
        workflow.add_node("follow_up_post_node", self.follow_up_post_node)
        mount_chat_node(workflow)
        workflow.add_conditional_edges(
            START,
            make_async_router(self.route_start),
            {
                "process_files_node": "process_files_node",
                "retrieve_node": "retrieve_node",
            },
        )
        workflow.add_edge("process_files_node", "retrieve_node")
        workflow.add_conditional_edges(
            "retrieve_node",
            make_async_router(self.route_after_retrieve),
            {
                "generate_node": "generate_prep_node",
                "__end__": END,
            },
        )
        workflow.add_edge("generate_prep_node", "chat")
        workflow.add_conditional_edges(
            "chat",
            make_async_router(make_chat_after_router()),
            {
                "generate_post_node": "generate_post_node",
                "follow_up_post_node": "follow_up_post_node",
            },
        )
        workflow.add_conditional_edges(
            "generate_post_node",
            make_async_router(self.route_after_generate),
            {
                "follow_up_node": "follow_up_prep_node",
                "__end__": END,
            },
        )
        workflow.add_edge("follow_up_prep_node", "chat")
        workflow.add_edge("follow_up_post_node", END)

        return workflow.compile(checkpointer=self.checkpointer)

    async def process_files_node(self, state: KnowledgeAgentState):
        """Download OBS files and convert them to bounded Markdown context."""
        obs_file_list = state.get("obs_file_list", [])
        upload_context = ""
        total_length = 0

        if obs_file_list:
            upload_texts = await download_list_convert(
                obs_file_list=obs_file_list,
                server_dir=self.knowledge_config.TEMP_DIR,
                bucket_name=self.knowledge_config.BUCKET_NAME,
                part_size=self.knowledge_config.PART_SIZE,
                task_num=self.knowledge_config.TASK_NUM,
                max_retries=self.knowledge_config.MAX_RETRIES,
                max_concurrency=self.knowledge_config.MAX_CONCURRENCY,
                max_workers=self.knowledge_config.MAX_WORKERS,
            )
            upload_context, _ = format_upload_context(
                upload_texts,
                max_tokens=self.knowledge_config.MAX_CONTEXT_CHARS,
                initial_length=total_length,
            )

        return {"upload_context": upload_context}

    async def retrieve_node(self, state: KnowledgeAgentState):
        """Retrieve and optionally rerank documents from CSS."""
        emit_progress("retrieving", 0, detail="querying knowledge base")
        retrieval_query = state.get("retrieval_query") or state["user_query"]
        role: CssRole = state.get("retrieval_role") or "general"
        limit = state.get("retrieval_limit")
        upload_context = state.get("upload_context", "")

        retrieve_options: dict[str, Any] = {
            "user_query": retrieval_query,
            "role": role,
            "limit": limit,
            "config": self.knowledge_config,
        }
        if limit is not None and role in ("data", "protocol"):
            retrieve_options["top_n"] = limit
        retrieve_response = await retrieve(**retrieve_options)

        try:
            validated_response = require_retrieval_result(retrieve_response)
        except RetrievalProtocolError as exc:
            raise retrieval_unavailable_error() from exc

        docs = validated_response["doc_list"]
        retrieval_outcome = validated_response["outcome"]
        retrieve_context, _ = format_retrieved_doc_context(
            docs,
            max_tokens=self.knowledge_config.MAX_CONTEXT_CHARS,
            initial_length=len(upload_context),
        )

        return {
            "retrieved_docs": docs,
            "retrieval_outcome": retrieval_outcome,
            "retrieve_context": retrieve_context,
            "final_response": {},
        }

    async def generate_prep_node(
        self,
        state: KnowledgeAgentState,
        runtime: Runtime[MemoryGraphContext] | None = None,
    ) -> dict[str, Any]:
        """Build chat payload and sentinel for primary answer generation."""
        user_query = state["user_query"]
        retrieve_context = state["retrieve_context"]
        upload_context = state.get("upload_context", "")
        answer_context = state.get("answer_context", "")

        if upload_context:
            chat_query = get_prompt(
                self.knowledge_config.PROMPT_FILE,
                "user/retrieval_file",
                {
                    "retrieve_results": retrieve_context,
                    "upload_context": upload_context,
                    "user_query": user_query,
                },
            )
        else:
            chat_query = get_prompt(
                self.knowledge_config.PROMPT_FILE,
                "user/retrieval",
                {
                    "retrieve_results": retrieve_context,
                    "user_query": user_query,
                },
            )

        if answer_context:
            chat_query = (
                "[conversation answer context]\n"
                f"{answer_context}\n"
                "[conversation answer context end]\n\n"
                f"{chat_query}"
            )

        memory_context = memory_context_for_graph(
            runtime.context if runtime is not None else None
        )
        if memory_context:
            chat_query = f"{memory_context}\n\n{chat_query}"

        chat_kwargs = build_chat_kwargs_for(
            self.knowledge_config,
            self.sensitive_config,
            with_follow_up=False,
            locale=state.get("locale"),
        )
        chat_payload = build_chat_input(
            user_query=chat_query,
            chat_kwargs=chat_kwargs,
            conversation_messages=_private_history_for_state(state),
        )
        return {
            "chat_payload": chat_payload,
            "pending_post": "generate_post_node",
        }

    async def _enrich_answer_dual_ids(self, content: str) -> str:
        """Append one dual-ID table for reliable rice genes in the answer."""
        lines = content.splitlines(keepends=True)
        split_at = next(
            (i for i, ln in enumerate(lines) if _REF_HEADING_RE.match(ln)),
            len(lines),
        )
        body, refs_tail = "".join(lines[:split_at]), "".join(lines[split_at:])
        ordered_ids, symbols = _extract_rice_mentions(body)
        if not ordered_ids:
            return content
        existing = _find_dual_id_table(body.splitlines())
        target_ids = (
            [g for g in ordered_ids if g.casefold() not in existing[2]]
            if existing is not None
            else ordered_ids
        )
        if not target_ids:
            return content
        retry = JsonPostRetry(
            timeout=float(getattr(self.knowledge_config, "TIMEOUT", 30.0)),
            max_retries=int(getattr(self.knowledge_config, "MAX_RETRIES", 2)),
            retriable_codes=tuple(
                getattr(
                    self.knowledge_config,
                    "RETRIABLE_CODES",
                    (429, 500, 502, 503, 504),
                )
            ),
            message="BI rice gene id lookup failed",
        )
        batch = await resolve_many(list(enumerate(target_ids)), retry=retry)
        return _append_dual_id_markdown(
            content,
            body,
            refs_tail,
            existing,
            _build_dual_id_rows(batch.rows, symbols),
        )

    async def _verify_claims_chat(self, prompt: str) -> dict[str, Any] | None:
        """Issue one opt-in post-hoc claim verification chat completion."""
        chat_kwargs = build_chat_kwargs_for(
            self.knowledge_config,
            self.sensitive_config,
            response_format={"type": "json_object"},
        )
        return await phyto_chat(user_query=prompt, **chat_kwargs)

    async def generate_post_node(
        self, state: KnowledgeAgentState
    ) -> dict[str, Any]:
        """Merge retrieved docs and dual-ID mapping into chat response."""
        emit_progress("generating", 0, detail="composing answer")
        phyto_response = dict(state.get("chat_response") or {})
        doc_list_payload = {
            "doc_list": state["retrieved_docs"],
            "total": len(state["retrieved_docs"]),
        }
        raw_choices = phyto_response.get("choices")
        if isinstance(raw_choices, list) and raw_choices:
            choices = [
                dict(c) if isinstance(c, Mapping) else c for c in raw_choices
            ]
            msg = choices[0].get("message")
            choices[0]["message"] = (
                {**dict(msg), **doc_list_payload}
                if msg is not None
                else doc_list_payload
            )
            phyto_response["choices"] = choices
        else:
            phyto_response["choices"] = [{"message": doc_list_payload}]
        phyto_response = normalize_chat_completion_dict(phyto_response)
        first_msg = phyto_response["choices"][0].get("message")
        if isinstance(first_msg, dict):
            raw_content = first_msg.get("content")
            if isinstance(raw_content, str) and raw_content.strip():
                enriched = await self._enrich_answer_dual_ids(raw_content)
                first_msg["content"] = enriched
                await self._attach_claim_evidence(
                    phyto_response,
                    first_msg,
                    enriched,
                    state.get("retrieved_docs") or (),
                )
        return {
            "main_response": phyto_response,
            "final_response": phyto_response,
        }

    async def _attach_claim_evidence(
        self,
        phyto_response: dict[str, Any],
        first_msg: dict[str, Any],
        answer_text: str,
        retrieved_docs: Sequence[Mapping[str, Any]],
    ) -> None:
        """Bind claims to evidence versions/locators after answer synthesis."""
        verify_enabled = bool(
            getattr(
                self.knowledge_config, "CLAIM_EVIDENCE_VERIFY_ENABLED", False
            )
        )
        max_claims = int(
            getattr(self.knowledge_config, "CLAIM_EVIDENCE_MAX_CLAIMS", 16)
        )
        max_calls = int(
            getattr(
                self.knowledge_config, "CLAIM_EVIDENCE_MAX_VERIFY_CALLS", 8
            )
        )
        claims = await verify_claim_evidence_post_hoc(
            answer_text=answer_text,
            doc_list=retrieved_docs,
            verifier_chat=self._verify_claims_chat if verify_enabled else None,
            verify_enabled=verify_enabled,
            verify_limits=(max_claims, max_calls),
        )
        if not claims:
            return
        first_msg["claim_evidence"] = list(claims)
        phyto_response["execution"] = replace_claim_evidence_artifact(
            phyto_response.get("execution"), claims
        )

    async def follow_up_prep_node(
        self,
        state: KnowledgeAgentState,
        runtime: Runtime[MemoryGraphContext] | None = None,
    ) -> dict[str, Any]:
        """Build the chat payload and sentinel for follow-up generation."""
        user_query = state["user_query"]
        phyto_response = state["main_response"]
        system_response_text = message_content(phyto_response)

        follow_up_query = get_prompt(
            self.knowledge_config.PROMPT_FILE,
            "system/follow_up_questions",
            {
                "user_query": user_query,
                "system_response": system_response_text,
            },
        )
        memory_context = memory_context_for_graph(
            runtime.context if runtime is not None else None
        )
        if memory_context:
            follow_up_query = f"{memory_context}\n\n{follow_up_query}"

        chat_kwargs = build_chat_kwargs_for(
            self.knowledge_config,
            self.sensitive_config,
            with_follow_up=False,
            locale=state.get("locale"),
        )
        chat_payload = build_chat_input(
            user_query=follow_up_query,
            chat_kwargs=chat_kwargs,
            conversation_messages=_private_history_for_state(state),
        )
        return {
            "chat_payload": chat_payload,
            "pending_post": "follow_up_post_node",
        }

    async def follow_up_post_node(
        self, state: KnowledgeAgentState
    ) -> dict[str, Any]:
        """Parse follow-up questions and merge them into ``main_response``."""
        follow_up_response = state.get("chat_response") or {}
        phyto_response = state["main_response"]

        follow_up_list = parse_follow_up_questions(
            message_content(follow_up_response)
        )

        phyto_response["choices"][0]["message"].update(
            {"follow_up_questions": follow_up_list}
        )

        return {
            "follow_up_questions": follow_up_list,
            "final_response": phyto_response,
        }

    def route_start(
        self, state: KnowledgeAgentState
    ) -> Literal["process_files_node", "retrieve_node"]:
        """Route to file processing when OBS files exist, else retrieval."""
        obs_file_list = state.get("obs_file_list")
        if obs_file_list and len(obs_file_list) > 0:
            return "process_files_node"
        return "retrieve_node"

    def route_after_retrieve(
        self, state: KnowledgeAgentState
    ) -> Literal["generate_node", "__end__"]:
        """Route to generation when ``is_generate`` is True, else END."""
        return "generate_node" if state["is_generate"] else "__end__"

    def route_after_generate(
        self, state: KnowledgeAgentState
    ) -> Literal["follow_up_node", "__end__"]:
        """Route to follow-up generation when ``is_follow_up`` is True."""
        return "follow_up_node" if state["is_follow_up"] else "__end__"

    def initial_state(
        self,
        user_query: str,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Build the graph's initial state dict from wrapper arguments."""
        return {
            "user_query": user_query,
            "locale": resolve_agent_locale(kwargs.get("locale")),
            "obs_file_list": kwargs.get("obs_file_list") or [],
            "conversation_messages": normalize_conversation_messages(
                kwargs.get("conversation_messages")
            ),
            "retrieval_query": kwargs.get("retrieval_query") or user_query,
            "answer_context": kwargs.get("answer_context", ""),
            "retrieval_role": kwargs.get("role") or "general",
            "retrieval_limit": kwargs.get("limit"),
            "upload_context": "",
            "retrieved_docs": [],
            "retrieval_outcome": "no_match",
            "retrieve_context": "",
            "main_response": {},
            "is_generate": kwargs.get("is_generate", True),
            "is_follow_up": kwargs.get("is_follow_up", True),
            "follow_up_questions": [],
            "final_response": {},
        }

    async def arun(
        self,
        user_query: str,
        **kwargs: Any,
    ):
        """Execute the KnowledgeAgent workflow.

        Args:
            user_query: The user's natural language query.
            **kwargs: Optional graph inputs and ``thread_id``.

        Returns:
            Final response dict or retrieved documents when
            ``is_generate`` is False.
        """
        is_generate = kwargs.get("is_generate", True)
        conversation_messages = normalize_conversation_messages(
            kwargs.get("conversation_messages")
        )
        initial_state = self.initial_state(
            user_query,
            obs_file_list=kwargs.get("obs_file_list"),
            role=kwargs.get("role") or "general",
            limit=kwargs.get("limit"),
            is_generate=is_generate,
            is_follow_up=kwargs.get("is_follow_up", True),
            locale=kwargs.get("locale"),
            conversation_messages=conversation_messages,
            retrieval_query=kwargs.get("retrieval_query"),
            answer_context=kwargs.get("answer_context", ""),
        )
        token = _set_private_conversation_messages(conversation_messages)
        try:
            final_state = await ainvoke_graph(
                self.app,
                initial_state,
                thread_id=kwargs.get("thread_id"),
            )
        finally:
            _reset_private_conversation_messages(token)

        if not is_generate:
            return final_state["retrieved_docs"]
        return merge_intermediate_state(final_state)


def _knowledge_config_with_overrides(**kwargs: Any):
    """Build a KnowledgeConfig copy from compatibility wrapper arguments."""
    return copy_config_with_overrides(
        KNOWLEDGE_CONFIG,
        kwargs,
        KNOWLEDGE_CONFIG_FIELD_MAP,
    )


def _knowledge_sensitive_config_with_overrides(**kwargs: Any):
    """Build a SensitiveConfig copy from compatibility wrapper arguments."""
    return copy_sensitive_config_with_overrides(
        get_sensitive_config(),
        kwargs,
        field_map=KNOWLEDGE_SENSITIVE_FIELD_MAP,
        secret_field_map=KNOWLEDGE_SECRET_FIELD_MAP,
    )


async def multi_retrieve_generate(
    user_query: str,
    obs_file_list: list[str] | None = None,
    is_generate: bool = True,
    is_follow_up: bool = True,
    **kwargs: Any,
) -> dict[str, Any]:
    """Compatibility wrapper around the LangGraph-based KnowledgeAgent."""
    knowledge_config = _knowledge_config_with_overrides(**kwargs)
    sensitive_config = _knowledge_sensitive_config_with_overrides(**kwargs)
    agent = get_cached_agent(
        "KnowledgeAgent",
        lambda: KnowledgeAgent(
            knowledge_config=knowledge_config,
            sensitive_config=sensitive_config,
        ),
        agent_fingerprint_values(
            knowledge_config=knowledge_config,
            sensitive_config=sensitive_config,
        ),
    )
    arun_kwargs: dict[str, Any] = {
        "user_query": user_query,
        "obs_file_list": obs_file_list or [],
        "role": kwargs.get("role") or "general",
        "limit": kwargs.get("limit"),
        "is_generate": is_generate,
        "is_follow_up": is_follow_up,
        "locale": resolve_agent_locale(kwargs.get("locale")),
    }
    for key in (
        "conversation_messages",
        "retrieval_query",
        "answer_context",
        "thread_id",
    ):
        if key in kwargs:
            arun_kwargs[key] = kwargs[key]
    return await agent.arun(**arun_kwargs)


def knowledge_stream_target(
    user_query: str,
    obs_file_list: list[str] | None = None,
    locale: SupportedLocale | None = None,
    *,
    conversation_messages: Sequence[Mapping[str, object]] = (),
    retrieval_query: str | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Return the cached KnowledgeAgent app + seeded streaming state."""
    config = _knowledge_config_with_overrides()
    sensitive = _knowledge_sensitive_config_with_overrides()
    agent = get_cached_agent(
        "KnowledgeAgent",
        lambda: KnowledgeAgent(
            knowledge_config=config,
            sensitive_config=sensitive,
        ),
        agent_fingerprint_values(
            knowledge_config=config,
            sensitive_config=sensitive,
        ),
    )
    return agent.app, agent.initial_state(
        user_query,
        obs_file_list=obs_file_list,
        locale=locale,
        conversation_messages=conversation_messages,
        retrieval_query=retrieval_query,
    )


async def retrieve_generate(
    user_query: str,
    role: CssRole = "general",
    limit: int | None = None,
    obs_file_list: list[str] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Compatibility wrapper for CSS retrieve and generate."""
    return await multi_retrieve_generate(
        user_query=user_query,
        obs_file_list=obs_file_list or [],
        role=role,
        limit=limit,
        **kwargs,
    )


def response_to_string(phyto_response: dict) -> str:
    """Convert a RAG response to a formatted string with numbered references.

    Args:
        phyto_response: RAG response mapping with ``choices`` containing
            ``message.content`` and ``message.doc_list``.

    Returns:
        Formatted string combining answer text and numbered references.
    """
    content = ""
    doc_list = []

    if (
        phyto_response
        and "choices" in phyto_response
        and len(phyto_response["choices"]) > 0
    ):
        choice = phyto_response["choices"][0]
        if "message" in choice and choice["message"] is not None:
            message = choice["message"]
            content = message.get("content", "")
            doc_list = message.get("doc_list", [])

    doc_string = ""
    for doc_id, doc in enumerate(doc_list):
        title = doc.get("title", "") if doc is not None else ""
        if title:
            if title[-3:] in ("pdf", "PDF"):
                doc_string += f"[{doc_id+1}] " + title[:-4] + "\n\n"
            else:
                doc_string += f"[{doc_id+1}] " + title + "\n\n"
    return content + "\n\n## Reference:\n\n" + doc_string
