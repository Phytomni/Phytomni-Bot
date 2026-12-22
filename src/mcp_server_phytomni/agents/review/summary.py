# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: lihu (lihu0628@qq.com)
#         maoyc_0316 (maoyc_0316@163.com)
#         xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Summary and follow-up nodes for the deep research review workflow.

Exports ReviewSummaryMixin, which synthesizes the revised subsections
into a final report, renumbers citations to the public ``[document:N]``
form, and attaches follow-up questions through prep + post pairs around
the shared chat node. Plugs into DeepResearchAgent via multiple
inheritance, sharing the ``self.review_config`` /
``self.sensitive_config`` surface owned by the assembling class.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from ...common.prompts import get_prompt
from ...common.responses import message_content, parse_json_list_fragment
from ...graphs.chat_adapters import build_chat_input
from ...mcp.formatting.cited import (
    build_claim_evidence_artifact_descriptor,
    extract_deterministic_claim_evidence,
    validate_claim_evidence_bindings,
    verify_claim_evidence_post_hoc,
)
from ...mcp.progress_events import emit_progress
from ._c5_review import (
    begin_follow_up_stage,
    begin_summary_stage,
    observe_follow_up_post,
    observe_summary_post,
    review_subcall_role_scope,
)
from .claim_review import (
    rebind_follow_up_draft,
    verify_review_draft,
)
from .helpers import build_review_chat_kwargs, renumber_citations_with_evidence
from .manuscript import scrub_review_manuscript
from .planning import MIN_REVIEW_DIMENSIONS

if TYPE_CHECKING:
    from .agent import DeepResearchState
else:
    DeepResearchState = dict[str, Any]


def pack_review_subsections(dimensions: list[str], reports: object) -> str:
    """Join audited subsection titles and bodies for the summary prompt.

    Args:
        dimensions: Ordered section headings from the planner.
        reports: Parallel ``revised_reports`` list; missing slots are
            empty content.

    Returns:
        One markdown blob with a Sub-section block per heading.
    """
    report_list = reports if isinstance(reports, list) else []
    parts: list[str] = []
    for index, title in enumerate(dimensions):
        report = report_list[index] if index < len(report_list) else {}
        content = ""
        if isinstance(report, dict):
            content = str(report.get("revised_report", "") or "")
        number = index + 1
        parts.append(
            f"- **Sub-section {number}**:\n"
            f"Title: {title}\n"
            f"Content: {content}"
        )
    return "\n\n".join(parts)


class ReviewSummaryMixin:
    """Summary synthesis and follow-up nodes for deep research.
    Both stages use the same review-agent chat and citation context."""

    async def summary_prep_node(
        self: Any, state: DeepResearchState
    ) -> dict[str, Any]:
        """Build the chat payload for the summary synthesis call.

        Mirrors the prompt-building half of ``summary_node``. The
        actual chat dispatch runs in the shared chat node;
        ``summary_post_node`` extracts ``summary_content`` from the
        response.

        Args:
            state: Current workflow state with revised subsection payloads.

        Returns:
            State delta with the ``ChatInput`` payload under
            ``chat_payload`` and ``"summary_post_node"`` under
            ``pending_post``.

        Raises:
            ValueError: If fewer than four audited dimensions are present.
        """
        dimensions = [
            str(item) for item in (state.get("research_dimensions") or [])
        ]
        if len(dimensions) < MIN_REVIEW_DIMENSIONS:
            raise ValueError("Invalid research dimensions from phyto_chat")
        summary_params: dict[str, str] = {
            "user_query": state["original_user_query"],
            "thesis": str(state.get("thesis") or ""),
            "in_scope": str(state.get("in_scope") or ""),
            "out_of_scope": str(state.get("out_of_scope") or ""),
            "subsections": pack_review_subsections(
                dimensions,
                state.get("revised_reports") or [],
            ),
        }

        chat_kwargs = build_review_chat_kwargs(
            self.review_config, self.sensitive_config, state.get("locale")
        )
        chat_payload = build_chat_input(
            get_prompt(
                self.review_config.PROMPT_FILE,
                "user/deep_research_summary",
                summary_params,
            ),
            chat_kwargs,
        )
        begin_summary_stage(state)
        return {
            "chat_payload": chat_payload,
            "pending_post": "summary_post_node",
        }

    async def summary_post_node(
        self: Any, state: DeepResearchState
    ) -> dict[str, Any]:
        """Parse the summary chat response into ``summary_content``.

        Mirrors the response-parsing half of ``summary_node`` but reads
        the chat response from ``state['chat_response']`` instead of
        awaiting a fresh ``_chat`` call.

        Args:
            state: Current workflow state. Reads ``chat_response``
                written by the shared chat node.

        Returns:
            State delta with the combined review text under
            ``summary_content``.
        """
        emit_progress("generating", 0, detail="composing summary")
        content = message_content(state.get("chat_response") or "")
        raw = (content or "No summary generated").replace("`", "")
        scrubbed = scrub_review_manuscript(
            raw,
            thesis=str(state.get("thesis") or ""),
            in_scope=str(state.get("in_scope") or ""),
            out_of_scope=str(state.get("out_of_scope") or ""),
        )
        verify_enabled = bool(
            getattr(self.review_config, "CLAIM_EVIDENCE_VERIFY_ENABLED", False)
        )
        docs = [
            *(state.get("all_raw_doc_list") or ()),
            *(state.get("add_doc_list") or ()),
        ]
        next_rev = int(state.get("c3_draft_revision") or 0) + 1
        c3_delta = await verify_review_draft(
            self,
            user_query=str(state.get("original_user_query") or ""),
            draft_text=scrubbed,
            docs=docs,
            draft_revision=next_rev,
        )
        if not verify_enabled:
            observe_summary_post(state, scrubbed)
            return {"summary_content": scrubbed, **c3_delta}
        max_claims = int(
            getattr(self.review_config, "CLAIM_EVIDENCE_MAX_CLAIMS", 16)
        )
        max_calls = int(
            getattr(self.review_config, "CLAIM_EVIDENCE_MAX_VERIFY_CALLS", 8)
        )

        async def _verify_chat(prompt: str) -> Any:
            with review_subcall_role_scope("summary", "claim_verifier"):
                return await self._chat(
                    prompt, response_format_override={"type": "json_object"}
                )

        claims = await verify_claim_evidence_post_hoc(
            answer_text=scrubbed,
            doc_list=docs,
            verifier_chat=_verify_chat,
            verify_enabled=True,
            verify_limits=(max_claims, max_calls),
        )
        observe_summary_post(state, scrubbed)
        if not claims:
            return {"summary_content": scrubbed, **c3_delta}
        return {
            "summary_content": scrubbed,
            "final_response": {"claim_evidence": list(claims)},
            **c3_delta,
        }

    async def follow_up_prep_node(
        self: Any, state: DeepResearchState
    ) -> dict[str, Any]:
        """Renumber citations and build the follow-up chat payload.

        Mirrors the pre-chat half of ``post_process_node``: runs
        ``_renumber_citations`` synchronously to obtain the formatted
        text and ordered document list, updates ``summary_content``
        with the renumbered text, and emits a ``ChatInput`` payload for
        the follow-up questions call. ``follow_up_post_node`` assembles
        ``final_response`` from the same renumbered text plus the LLM's
        follow-up list.

        Args:
            state: Current workflow state with ``summary_content``,
                ``all_raw_doc_list``, ``add_doc_list``, and
                ``original_user_query``.

        Returns:
            State delta with ``summary_content`` updated to the
            renumbered text, the ordered reference list under
            ``ordered_doc_list``, a ``ChatInput`` payload under
            ``chat_payload``, and ``"follow_up_post_node"`` under
            ``pending_post``.
        """
        staged_final = state.get("final_response")
        staged_claims = (
            staged_final.get("claim_evidence")
            if isinstance(staged_final, Mapping)
            else None
        ) or ()
        formatted_text, ordered_doc_list, rebound_claims = (
            renumber_citations_with_evidence(
                state["summary_content"],
                [*state["all_raw_doc_list"], *state["add_doc_list"]],
                staged_claims,
            )
        )
        chat_kwargs = build_review_chat_kwargs(
            self.review_config,
            self.sensitive_config,
            state.get("locale"),
            with_follow_up=True,
        )
        chat_payload = build_chat_input(
            get_prompt(
                self.review_config.PROMPT_FILE,
                "system/follow_up_questions",
                {
                    "user_query": state["original_user_query"],
                    "system_response": formatted_text,
                },
            ),
            chat_kwargs,
        )
        begin_follow_up_stage(state)
        delta: dict[str, Any] = {
            "summary_content": formatted_text,
            "ordered_doc_list": ordered_doc_list,
            "chat_payload": chat_payload,
            "pending_post": "follow_up_post_node",
        }
        delta.update(
            rebind_follow_up_draft(
                self, state, formatted_text, ordered_doc_list
            )
        )
        if rebound_claims:
            delta["final_response"] = {"claim_evidence": list(rebound_claims)}
        return delta

    async def follow_up_post_node(
        self: Any, state: DeepResearchState
    ) -> dict[str, Any]:
        """Assemble ``final_response`` from the follow-up chat response.

        Mirrors the response-handling half of ``post_process_node`` but
        reads the follow-up answer from ``state['chat_response']``
        instead of awaiting a fresh ``_chat`` call. The renumbered text
        and ordered document list were both produced by
        ``follow_up_prep_node`` and read straight from state; re-running
        ``_renumber_citations`` here would see the already-renumbered
        ``[document:N]`` text (which the citation pattern does not match)
        and recover an empty list.

        Args:
            state: Current workflow state. Reads ``chat_response``
                (follow-up questions), ``summary_content`` (renumbered
                formatted text), and ``ordered_doc_list`` (the ordered
                references staged by the prep node).

        Returns:
            State delta with ``final_response`` carrying the chat-
            completions-style envelope.
        """
        follow_up_content = message_content(state.get("chat_response") or "")
        follow_up_list = parse_json_list_fragment(follow_up_content)
        formatted_text = state["summary_content"]
        ordered_doc_list = state.get("ordered_doc_list") or []
        staged_final = state.get("final_response")
        staged_claims = (
            staged_final.get("claim_evidence")
            if isinstance(staged_final, Mapping)
            else None
        )
        claims = (
            validate_claim_evidence_bindings(staged_claims, ordered_doc_list)
            if isinstance(staged_claims, Sequence)
            and not isinstance(staged_claims, (str, bytes))
            and staged_claims
            else extract_deterministic_claim_evidence(
                formatted_text, ordered_doc_list
            )
        )
        message_payload: dict[str, Any] = {
            "content": formatted_text,
            "doc_list": ordered_doc_list,
            "total": 10000,
            "follow_up_questions": follow_up_list,
        }
        final_response: dict[str, Any] = {
            "choices": [{"message": message_payload}]
        }
        if claims:
            message_payload["claim_evidence"] = list(claims)
            descriptor, _payload = build_claim_evidence_artifact_descriptor(
                claims
            )
            final_response["execution"] = {"artifacts": [descriptor]}
        observe_follow_up_post(state, final_response)
        return {"final_response": final_response}
