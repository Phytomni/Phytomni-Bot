# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
"""SDK transport errors constructed with the SDK's own request types."""

from __future__ import annotations

import importlib
from typing import Any

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    DefaultHttpxClient,
)

__all__ = [
    "openai_connection_error",
    "openai_status_error",
    "openai_status_response",
    "openai_timeout_error",
]

_PLACEHOLDER_URL = "https://example.invalid/v1"


def openai_connection_error(url: str) -> APIConnectionError:
    """Build a connection error carrying private request and message data."""
    with DefaultHttpxClient() as client:
        return APIConnectionError(
            message=url,
            request=client.build_request("POST", url),
        )


def openai_timeout_error(url: str) -> APITimeoutError:
    """Build a timeout error without retaining an open transport client."""
    with DefaultHttpxClient() as client:
        return APITimeoutError(client.build_request("POST", url))


def openai_status_response(
    status_code: int, url: str, content: bytes = b""
) -> Any:
    """Build a response from the HTTP package the SDK itself uses.

    openai 2.x types its errors with ``httpx`` and 3.x with ``httpx2``; the
    response class is taken from the SDK's own request so both releases
    type-check and behave the same.
    """
    with DefaultHttpxClient() as client:
        request = client.build_request("POST", url)
    http_package = importlib.import_module(
        type(request).__module__.partition(".")[0]
    )
    return http_package.Response(status_code, content=content, request=request)


def openai_status_error[ErrorT: APIStatusError](
    error_type: type[ErrorT], status_code: int, message: str
) -> ErrorT:
    """Build a bodiless status error for a placeholder endpoint."""
    response = openai_status_response(status_code, _PLACEHOLDER_URL)
    return error_type(message, response=response, body=None)
