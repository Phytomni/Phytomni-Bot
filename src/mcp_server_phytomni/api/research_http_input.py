# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
"""Opaque HTTP input bag for durable Research admission."""

from __future__ import annotations

from typing import Any

from ..runtime.request_context import current_request_user


class ResearchHttpAdmissionInput:
    """Preserve flat HTTP fields in one detached immutable-shaped bag."""

    __slots__ = ("_values", "failed_run_id")

    def __init__(self, **values: Any) -> None:
        object.__setattr__(self, "_values", dict(values))
        # Private launch receipt, never a caller field or public error detail.
        self.failed_run_id: str | None = None

    @property
    def delegated_owner(self) -> str | None:
        """A scoped file assertion never supplies the run owner."""
        return self.get("delegated_owner")

    @classmethod
    def for_caller(
        cls, *, attachment_owner: str, **values: Any
    ) -> ResearchHttpAdmissionInput:
        """Use the authenticated caller for run and replay ownership."""
        owner = current_request_user()
        if values["managed_asset_ids"] and attachment_owner != owner:
            values["delegated_owner"] = attachment_owner
        return cls(owner=owner, **values)

    def __getattr__(self, name: str) -> Any:
        try:
            return self._values[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def as_dict(self) -> dict[str, Any]:
        """Return a detached mapping for diagnostics and tests."""
        return dict(self._values)

    def get(self, name: str, default: Any = None) -> Any:
        """Read one optional value without raising for malformed input."""
        return self._values.get(name, default)


__all__ = ["ResearchHttpAdmissionInput"]
