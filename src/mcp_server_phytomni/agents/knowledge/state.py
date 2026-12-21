# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""State schema for KnowledgeAgent.

Note on annotations: do NOT enable ``from __future__ import annotations``
here. Pydantic / LangGraph schema inspection evaluates ``Required`` and
field annotations cleanly on live types.
"""

from typing import Any, NotRequired, Required

from typing_extensions import TypedDict

from ...common.css import CssRole
from ...runtime.locale import SupportedLocale
from .retrieval_result import RetrievalOutcome


class KnowledgeInput(TypedDict, total=False):
    """Input surface accepted by the compiled KnowledgeAgent subgraph.

    Only ``user_query`` is required. All remaining keys have runtime
    defaults populated by :meth:`KnowledgeAgent.retrieve_node` or
    inherited from the parent config when omitted.
    """

    user_query: Required[str]
    locale: SupportedLocale
    obs_file_list: list[str] | None
    conversation_messages: list[dict[str, str]]
    retrieval_query: str
    answer_context: str
    retrieval_role: CssRole
    retrieval_limit: int | None
    is_generate: bool
    is_follow_up: bool


class KnowledgeOutput(TypedDict):
    """Answer surface exposed to the parent graph after compile.

    All three keys ship populated because the same compiled subgraph
    serves the retrieve-only and the generate paths: callers pick
    one based on the originally requested ``is_generate`` flag,
    mirroring the existing ``KnowledgeAgent.arun`` bifurcation.
    """

    retrieved_docs: list[dict[str, Any]]
    retrieval_outcome: RetrievalOutcome
    final_response: dict[str, Any]


class KnowledgeState(TypedDict):
    """Full working state spanning input, intermediate, and output.

    Field set mirrors the legacy ``KnowledgeAgentState`` plus three
    optional keys (``pending_post`` / ``chat_payload`` /
    ``chat_response``) that the prep+post split needs when the chat
    flag is on: prep nodes stage the post-chat node name on
    ``pending_post`` and the ``ChatInput`` dict on ``chat_payload``;
    the shared chat node writes its return to ``chat_response`` for
    the post node to consume. All three default to absence and are
    ignored on the legacy single-node path.
    """

    user_query: str
    locale: SupportedLocale
    obs_file_list: list[str] | None
    conversation_messages: list[dict[str, str]]
    retrieval_query: str
    answer_context: str
    retrieval_role: CssRole
    retrieval_limit: int | None
    upload_context: str
    retrieved_docs: list[dict[str, Any]]
    retrieval_outcome: RetrievalOutcome
    retrieve_context: str
    main_response: dict[str, Any]
    is_generate: bool
    is_follow_up: bool
    follow_up_questions: list[dict]
    final_response: dict[str, Any]
    pending_post: str | None
    chat_payload: dict[str, Any] | None
    chat_response: dict[str, Any] | None
    _c3_pre_renumber_docs: NotRequired[list[dict[str, Any]]]
    _c3_raw_citation_bindings: NotRequired[list[tuple[str, str]]]
    _c3_verification_run: NotRequired[Any]


KnowledgeAgentState = KnowledgeState
