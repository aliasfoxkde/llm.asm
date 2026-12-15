#!/usr/bin/env python3
"""Runtime-owned model object binding the validated catalog and range-reader."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Self  # type: ignore[attr-defined]

from inkling_tensor_views import InklingTensorCatalog, VerifiedTensorPayloads


@dataclass(frozen=True)
class RequiredTensorRole:
    """A tensor role required by the runtime."""

    name: str
    role: str
    min_bytes: int


class InklingRuntimeModel:
    """Runtime-owned model object with validated catalog and range-reader binding."""

    def __init__(
        self,
        catalog: InklingTensorCatalog,
        payloads: VerifiedTensorPayloads,
        required_roles: list[RequiredTensorRole],
    ):
        self.catalog = catalog
        self.payloads = payloads
        self.required_roles = required_roles
        self._validated = False
        self._closed = False

    @classmethod
    def open(
        cls,
        catalog: InklingTensorCatalog,
        path: str | Path,
        required_roles: list[RequiredTensorRole],
    ) -> Self:
        """Open the model with catalog and range-reader binding."""
        payloads = VerifiedTensorPayloads(catalog, path)
        model = cls(catalog, payloads, required_roles)
        model._validate_required_roles()
        model._validated = True
        return model

    def _validate_required_roles(self) -> None:
        """Validate all required tensor roles are present and have sufficient size."""
        seen_names: set[str] = set()
        for role in self.required_roles:
            if role.name in seen_names:
                raise ValueError(f"duplicate required tensor role: {role.name}")
            seen_names.add(role.name)

            try:
                view = self.catalog.get(role.name)
            except KeyError as exc:
                raise ValueError(f"unknown required tensor: {role.name}") from exc

            if view.role != role.role:
                raise ValueError(f"tensor {role.name} has role {view.role}, expected {role.role}")

            if view.byte_size < role.min_bytes:
                raise ValueError(
                    f"tensor {role.name} has {view.byte_size} bytes, "
                    f"minimum required is {role.min_bytes}"
                )

    def read_tensor(self, name: str) -> bytes:
        """Read the complete tensor payload."""
        if self._closed:
            raise ValueError("model is closed")
        if not self._validated:
            raise ValueError("model is not validated")

        view = self.catalog.get(name)
        return self.payloads.read_range(name, 0, view.byte_size)  # type: ignore[no-any-return]

    def read_tensor_range(self, name: str, offset: int, length: int) -> bytes:
        """Read a bounded byte range from a tensor."""
        if self._closed:
            raise ValueError("model is closed")
        if not self._validated:
            raise ValueError("model is not validated")

        return self.payloads.read_range(name, offset, length)  # type: ignore[no-any-return]

    def verify_identity(self) -> None:
        """Re-verify the source file identity."""
        if self._closed:
            raise ValueError("model is closed")

        self.payloads.verify_identity()

    def close(self) -> None:
        """Close the model and release resources."""
        if not self._closed:
            self.payloads.close()
            self._closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()
