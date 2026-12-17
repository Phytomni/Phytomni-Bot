# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Offline checks for the native branch of the concurrent HTTP smoke."""

from __future__ import annotations

from unittest.mock import AsyncMock

import httpx
import pytest
from e2e.helpers import polling
from e2e.helpers.api_server import ApiServer, auth_header
from e2e.helpers.assertions import assert_data_answer
from e2e.helpers.http_runs import (
    complete_chat_completion,
    post_agent_run,
)
from e2e.helpers.loopback_process import BoundedLogTail
from tests.support.http_fakes import running_agent_run_body

_SERVER = ApiServer("http://test", "test", "u1", "", "", BoundedLogTail(1))
_ANSWER = {"formatted": {"answer": "2 rows x 3 columns"}}


async def _post_data(client: httpx.AsyncClient) -> str:
    return await post_agent_run(
        client, _SERVER, "data", {"user_query": "How many genes?"}
    )


@pytest.fixture(name="client")
def client_fixture() -> AsyncMock:
    """Only the HTTP boundary is scripted."""
    client = AsyncMock(spec=httpx.AsyncClient)
    client.post.return_value = httpx.Response(
        202, json=running_agent_run_body("run-data", "data")
    )
    return client


async def test_accepted_run_uses_only_terminal_answer(
    client: AsyncMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A running acknowledgement cannot satisfy the data assertion."""
    monkeypatch.setattr(polling.asyncio, "sleep", AsyncMock())
    client.get.side_effect = [
        httpx.Response(200, json={"status": "running", "result": {}}),
        httpx.Response(200, json={"status": "succeeded", "result": _ANSWER}),
    ]

    answer = await _post_data(client)

    assert_data_answer(answer)
    assert answer == "2 rows x 3 columns"
    client.post.assert_awaited_once_with(
        "/v1/agents/data/runs",
        json={"arguments": {"user_query": "How many genes?"}},
        headers=auth_header(_SERVER),
    )
    assert client.get.await_count == 2
    for call in client.get.await_args_list:
        assert call.args == ("/v1/runs/run-data",)
        assert call.kwargs["headers"] == auth_header(_SERVER)
        assert call.kwargs["timeout"] > 0


async def test_sync_answer_needs_no_poll(client: AsyncMock) -> None:
    """A completed native POST keeps its original result."""
    client.post.return_value = httpx.Response(
        200, json={"status": "succeeded", "result": _ANSWER}
    )
    assert_data_answer(await _post_data(client))
    client.get.assert_not_awaited()


async def test_run_success_does_not_prove_data_success(
    client: AsyncMock,
) -> None:
    """A zero-row result still fails the shared business assertion."""
    client.get.return_value = httpx.Response(
        200,
        json={
            "status": "succeeded",
            "result": {"formatted": {"answer": "0 rows x 3 columns"}},
        },
    )
    answer = await _post_data(client)
    with pytest.raises(AssertionError, match="0 rows"):
        assert_data_answer(answer)


@pytest.mark.parametrize(
    "identity",
    [
        {"id": "other"},
        {"run_id": None},
        {"run_id": ""},
        {"run_id": " "},
        {"run_id": 17},
        {"run_id": "../other"},
        {"run_id": "a?b"},
        {"run_id": "run-data", "id": "other"},
    ],
)
async def test_invalid_run_id_never_polled(
    client: AsyncMock, identity: dict[str, object]
) -> None:
    """A missing or unsafe run id is not a usable status path."""
    client.post.return_value = httpx.Response(
        202, json={"status": "running", **identity}
    )
    with pytest.raises(AssertionError, match="run_id"):
        await _post_data(client)
    client.get.assert_not_awaited()


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(202, json=[]),
        httpx.Response(202, json={"run_id": "run-data", "status": "failed"}),
        httpx.Response(200, json={"status": "failed", "result": _ANSWER}),
        httpx.Response(
            200,
            json={
                "status": "succeeded",
                "result": {"formatted": {"answer": " "}},
            },
        ),
    ],
)
async def test_bad_submission_rejected_before_polling(
    client: AsyncMock, response: httpx.Response
) -> None:
    """Malformed or contradictory envelopes cannot produce a valid run."""
    client.post.return_value = response
    with pytest.raises(AssertionError):
        await _post_data(client)
    client.get.assert_not_awaited()


@pytest.mark.parametrize("status", ["failed", "cancelled", "input_required"])
async def test_unsuccessful_status_rejects_even_valid_answer(
    client: AsyncMock, status: str
) -> None:
    """A non-successful run must stop immediately, even with a summary."""
    client.get.side_effect = [
        httpx.Response(200, json={"status": status, "result": _ANSWER})
    ]
    with pytest.raises(AssertionError, match=status):
        await _post_data(client)


async def test_poll_timeout_is_not_an_empty_answer(client: AsyncMock) -> None:
    """Preserve the shared polling deadline error."""
    client.get.side_effect = httpx.ReadTimeout("read timed out")
    with pytest.raises(polling.TaskPollingTimeoutError):
        await _post_data(client)


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"status": "unknown"},
        {"status": "succeeded", "run_id": "other", "result": _ANSWER},
        {"status": "succeeded", "id": "other", "result": _ANSWER},
        {"status": "succeeded", "result": []},
        {"status": "succeeded", "result": {"formatted": {"answer": 42}}},
    ],
)
async def test_malformed_poll_fails_immediately(
    client: AsyncMock, body: dict[str, object]
) -> None:
    """Invalid status payloads must not be retried or coerced to text."""
    client.get.side_effect = [httpx.Response(200, json=body)]
    with pytest.raises(AssertionError):
        await _post_data(client)


async def test_review_chat_completion_resumes_input_required(
    client: AsyncMock,
) -> None:
    """phyto-review resumes an approval interrupt and returns markdown."""
    client.post.side_effect = [
        httpx.Response(
            200,
            json={
                "status": "input_required",
                "run_id": "run-review-1",
                "interrupt": {"thread_id": "run-review-1"},
            },
        ),
        httpx.Response(
            200,
            json={
                "status": "succeeded",
                "result": {
                    "formatted": {
                        "answer": (
                            "## S1\n\nBody\n\n## S2\n\nMore\n\n## S3\n\nEnd"
                        )
                    }
                },
            },
        ),
    ]

    answer = await complete_chat_completion(
        client,
        _SERVER,
        model="phyto-review",
        user_query="Review scRNA-seq in rice",
        allow_review_resume=True,
    )

    assert "## S1" in answer
    assert client.post.await_count == 2
    first, second = client.post.await_args_list
    assert first.args == ("/v1/chat/completions",)
    assert second.args == ("/v1/runs/run-review-1/resume",)
    assert second.kwargs["json"] == {"approved": True, "edits": ""}
    assert second.kwargs["headers"] == auth_header(_SERVER)


@pytest.mark.parametrize(
    "model",
    ["phyto-chat", "phyto-knowledge", "phyto-brief-gene"],
)
async def test_non_review_model_rejects_input_required(
    client: AsyncMock, model: str
) -> None:
    """Non-review models must never silently accept an input_required pause."""
    client.post.return_value = httpx.Response(
        200,
        json={"status": "input_required", "run_id": "run-unexpected"},
    )
    with pytest.raises(AssertionError, match="choices"):
        await complete_chat_completion(
            client,
            _SERVER,
            model=model,
            user_query="hello",
            allow_review_resume=True,
        )
    assert client.post.await_count == 1


@pytest.mark.parametrize(
    "resume_response",
    [
        httpx.Response(500, text="resume crashed"),
        httpx.Response(200, json={"status": "failed", "result": {}}),
        httpx.Response(
            200,
            json={
                "status": "succeeded",
                "result": {"formatted": {"answer": "   "}},
            },
        ),
    ],
)
async def test_review_resume_failure_or_empty_answer_raises(
    client: AsyncMock, resume_response: httpx.Response
) -> None:
    """Failed or empty resumed Review responses must raise AssertionError."""
    client.post.side_effect = [
        httpx.Response(
            200,
            json={"status": "input_required", "run_id": "run-review-2"},
        ),
        resume_response,
    ]
    with pytest.raises(AssertionError):
        await complete_chat_completion(
            client,
            _SERVER,
            model="phyto-review",
            user_query="Review scRNA-seq in rice",
            allow_review_resume=True,
        )
