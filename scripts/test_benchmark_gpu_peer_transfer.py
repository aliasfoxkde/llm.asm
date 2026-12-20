#!/usr/bin/env python3
"""Deterministic tests for the pure helpers in the GPU peer-transfer benchmark.

The benchmark itself requires CUDA hardware; only the driver-symbol resolution
and error helpers are exercised here so the module stays covered without a GPU.
"""

from __future__ import annotations

import unittest

from benchmark_gpu_peer_transfer import CUDA_OK, CudaError, Driver, check


class _FakeLib:
    """Minimal stand-in for a ctypes.CDLL exposing attribute lookups."""

    def __init__(self, versioned: dict[str, str], plain: dict[str, str]) -> None:
        self._versioned = versioned
        self._plain = plain

    def __getattr__(self, name: str) -> str:
        if name in self._versioned:
            return self._versioned[name]
        if name in self._plain:
            return self._plain[name]
        raise AttributeError(name)


class CudaErrorTest(unittest.TestCase):
    def test_error_message_and_code(self) -> None:
        error = CudaError(700, "cuMemAlloc")
        self.assertEqual(error.code, 700)
        self.assertEqual(str(error), "cuMemAlloc: CUDA error 700")
        self.assertIsInstance(error, RuntimeError)


class CheckTest(unittest.TestCase):
    def test_ok_code_returns_none(self) -> None:
        check(CUDA_OK, "cuInit")

    def test_nonzero_code_raises_with_message(self) -> None:
        with self.assertRaisesRegex(CudaError, "cuCtxPushCurrent: CUDA error 1"):
            check(1, "cuCtxPushCurrent")


class DriverResolutionTest(unittest.TestCase):
    def test_prefers_versioned_symbol_when_present(self) -> None:
        versioned = {"cuMemAlloc": "v2-fn"}
        plain = {"cuMemAlloc": "plain-fn"}
        driver = Driver(_FakeLib(versioned, plain))
        self.assertEqual(driver.cuMemAlloc, "v2-fn")

    def test_falls_back_to_unversioned_symbol(self) -> None:
        driver = Driver(_FakeLib({}, {"cuInit": "plain-init"}))
        self.assertEqual(driver.cuInit, "plain-init")

    def test_missing_symbol_raises_attribute_error(self) -> None:
        driver = Driver(_FakeLib({}, {}))
        with self.assertRaises(AttributeError):
            driver.cuNoSuchSymbol  # noqa: B018


if __name__ == "__main__":
    unittest.main()
