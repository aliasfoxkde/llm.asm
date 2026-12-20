#!/usr/bin/env python3
"""Measure inter-GPU peer bandwidth, latency and failure behavior (P2.10).

Uses the CUDA Driver API through ctypes (repo convention; no nvcc on T5500).
For every ordered GPU pair it reports:
- ``can_access_peer`` from the driver
- peer copy bandwidth over a fixed buffer size, with a data-integrity check
- small-copy round-trip latency
- the error code (and fallback bandwidth, if any) when peer access is disabled

Buffers are allocated under the context that owns them, so peer copies truly
cross devices; a single-device DtoD control would otherwise mask the result.
The script never mutates GPU state beyond enabling/disabling peer access in
its own contexts, and exits non-zero on any unexpected driver error.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import sys
from collections.abc import Callable
from typing import TypeVar

_T = TypeVar("_T")

CUDA_OK = 0
BUFFER_BYTES = 64 * 1024 * 1024
LATENCY_BYTES = 4096
BANDWIDTH_REPEATS = 5
LATENCY_REPEATS = 20
PATTERN = 0xAB


class CudaError(RuntimeError):
    def __init__(self, code: int, what: str) -> None:
        super().__init__(f"{what}: CUDA error {code}")
        self.code = code


class Driver:
    """Resolves CUDA 13 driver symbols, preferring the versioned entry point.

    On the CUDA 13 driver tested (2026-12-20, T5500), unversioned
    ``cuMemAlloc`` returned ``CUDA_ERROR_INVALID_CONTEXT`` while
    ``cuMemAlloc_v2`` succeeded, so versioned names are preferred when present.
    """

    def __init__(self, lib: ctypes.CDLL) -> None:
        self._lib = lib

    def __getattr__(self, name: str):
        resolved = getattr(self._lib, name + "_v2", None)
        if resolved is None:
            resolved = getattr(self._lib, name)
        return resolved


def load_driver() -> Driver:
    lib = ctypes.CDLL("libcuda.so.1")
    for name in (
        "cuInit",
        "cuDeviceGetCount",
        "cuDeviceGet",
        "cuDeviceGetUuid",
        "cuDevicePrimaryCtxRetain",
        "cuDevicePrimaryCtxRelease",
        "cuCtxPushCurrent",
        "cuCtxPopCurrent",
        "cuDeviceCanAccessPeer",
        "cuCtxEnablePeerAccess",
        "cuCtxDisablePeerAccess",
        "cuMemAlloc",
        "cuMemFree",
        "cuMemsetD8",
        "cuMemcpyDtoH",
        "cuMemcpyPeerAsync",
        "cuStreamCreate",
        "cuStreamSynchronize",
        "cuStreamDestroy",
        "cuEventCreate",
        "cuEventRecord",
        "cuEventSynchronize",
        "cuEventElapsedTime",
        "cuEventDestroy",
    ):
        if getattr(lib, name + "_v2", None) is None:
            getattr(lib, name)
    return Driver(lib)


def check(code: int, what: str) -> None:
    if code != CUDA_OK:
        raise CudaError(code, what)


def uuid_hex(lib: Driver, dev: int) -> str:
    buf = ctypes.create_string_buffer(16)
    check(lib.cuDeviceGetUuid(buf, dev), "cuDeviceGetUuid")
    return buf.raw.hex()


def with_ctx(lib: Driver, ctx: ctypes.c_void_p, fn: Callable[[], _T]) -> _T:
    """Run fn with ctx current; restore the previous current context after."""
    popped = ctypes.c_void_p()
    check(lib.cuCtxPushCurrent(ctx), "cuCtxPushCurrent")
    try:
        return fn()
    finally:
        check(lib.cuCtxPopCurrent(ctypes.byref(popped)), "cuCtxPopCurrent")


def alloc_under(lib: Driver, ctx: ctypes.c_void_p, size: int) -> ctypes.c_void_p:
    ptr = ctypes.c_void_p()

    def _alloc() -> ctypes.c_void_p:
        check(lib.cuMemAlloc(ctypes.byref(ptr), size), "cuMemAlloc")
        return ptr

    return with_ctx(lib, ctx, _alloc)


def free_under(lib: Driver, ctx: ctypes.c_void_p, ptr: ctypes.c_void_p) -> None:
    with_ctx(lib, ctx, lambda: check(lib.cuMemFree(ptr), "cuMemFree"))


def measure_pair(lib: Driver, dev: int, peer: int) -> dict:
    can = ctypes.c_int(0)
    check(lib.cuDeviceCanAccessPeer(ctypes.byref(can), dev, peer), "cuDeviceCanAccessPeer")
    result: dict = {"from": dev, "to": peer, "can_access_peer": bool(can.value)}
    if not can.value:
        return result

    ctx = ctypes.c_void_p()
    peer_ctx = ctypes.c_void_p()
    check(lib.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev), "cuDevicePrimaryCtxRetain")
    check(
        lib.cuDevicePrimaryCtxRetain(ctypes.byref(peer_ctx), peer), "cuDevicePrimaryCtxRetain peer"
    )
    try:
        # CUDA 13 driver bug: writes to the peer buffer (memset/HtoD) after
        # cuCtxEnablePeerAccess are invisible to subsequent peer copies.
        # Initialize src before enabling peer access.
        dst = alloc_under(lib, ctx, BUFFER_BYTES)
        src = alloc_under(lib, peer_ctx, BUFFER_BYTES)
        with_ctx(
            lib,
            peer_ctx,
            lambda: check(lib.cuMemsetD8(src, PATTERN, BUFFER_BYTES), "cuMemsetD8"),
        )
        with_ctx(
            lib, ctx, lambda: check(lib.cuCtxEnablePeerAccess(peer_ctx, 0), "cuCtxEnablePeerAccess")
        )

        stream = ctypes.c_void_p()
        start = ctypes.c_void_p()
        stop = ctypes.c_void_p()

        def _create() -> None:
            check(lib.cuStreamCreate(ctypes.byref(stream), 0), "cuStreamCreate")
            check(lib.cuEventCreate(ctypes.byref(start), 0), "cuEventCreate start")
            check(lib.cuEventCreate(ctypes.byref(stop), 0), "cuEventCreate stop")

        with_ctx(lib, ctx, _create)
        try:
            with_ctx(
                lib,
                ctx,
                lambda: check(
                    lib.cuMemcpyPeerAsync(dst, ctx, src, peer_ctx, BUFFER_BYTES, stream), "warmup"
                ),
            )
            check(lib.cuStreamSynchronize(stream), "warmup sync")

            # Integrity: pattern on src must arrive on dst across devices.
            with_ctx(
                lib,
                ctx,
                lambda: check(
                    lib.cuMemcpyPeerAsync(dst, ctx, src, peer_ctx, BUFFER_BYTES, stream), "copy"
                ),
            )
            check(lib.cuStreamSynchronize(stream), "copy sync")
            head = (ctypes.c_ubyte * 16)()

            def _readback() -> None:
                check(lib.cuMemcpyDtoH(head, dst, 16), "cuMemcpyDtoH")

            with_ctx(lib, ctx, _readback)
            result["integrity_ok"] = all(byte == PATTERN for byte in head)

            def _record_copy() -> None:
                check(lib.cuEventRecord(start, stream), "record start")
                check(
                    lib.cuMemcpyPeerAsync(dst, ctx, src, peer_ctx, BUFFER_BYTES, stream),
                    "copy",
                )
                check(lib.cuEventRecord(stop, stream), "record stop")

            times = []
            for _ in range(BANDWIDTH_REPEATS):
                with_ctx(lib, ctx, _record_copy)
                check(lib.cuEventSynchronize(stop), "sync stop")
                ms = ctypes.c_float(0)
                check(lib.cuEventElapsedTime(ctypes.byref(ms), start, stop), "elapsed")
                times.append(ms.value)
            best = min(times)
            result["bandwidth_gbs"] = round(BUFFER_BYTES / (best / 1e3) / 1e9, 3)
            result["bandwidth_ms_median"] = round(sorted(times)[len(times) // 2], 4)

            small_src = alloc_under(lib, peer_ctx, LATENCY_BYTES)
            small_dst = alloc_under(lib, ctx, LATENCY_BYTES)

            def _record_roundtrip() -> None:
                check(lib.cuEventRecord(start, stream), "record lat start")
                check(
                    lib.cuMemcpyPeerAsync(
                        small_dst, ctx, small_src, peer_ctx, LATENCY_BYTES, stream
                    ),
                    "latency a",
                )
                check(
                    lib.cuMemcpyPeerAsync(
                        small_src, peer_ctx, small_dst, ctx, LATENCY_BYTES, stream
                    ),
                    "latency b",
                )
                check(lib.cuEventRecord(stop, stream), "record lat stop")

            round_trips = []
            for _ in range(LATENCY_REPEATS):
                with_ctx(lib, ctx, _record_roundtrip)
                check(lib.cuEventSynchronize(stop), "latency sync stop")
                t0 = ctypes.c_float(0)
                check(lib.cuEventElapsedTime(ctypes.byref(t0), start, stop), "latency elapsed")
                round_trips.append(t0.value)
            result["latency_us_median"] = round(sorted(round_trips)[len(round_trips) // 2] * 1e3, 2)
            free_under(lib, peer_ctx, small_src)
            free_under(lib, ctx, small_dst)

            # Failure behavior: with peer access disabled, characterize the copy.
            with_ctx(
                lib,
                ctx,
                lambda: check(lib.cuCtxDisablePeerAccess(peer_ctx), "cuCtxDisablePeerAccess"),
            )
            disabled_code = ctypes.c_int(0)

            def _disabled_copy() -> None:
                check(lib.cuEventRecord(start, stream), "record disabled start")
                disabled_code.value = lib.cuMemcpyPeerAsync(
                    dst, ctx, src, peer_ctx, BUFFER_BYTES, stream
                )
                check(lib.cuEventRecord(stop, stream), "record disabled stop")

            with_ctx(lib, ctx, _disabled_copy)
            check(lib.cuEventSynchronize(stop), "disabled sync")
            code = disabled_code.value
            disabled_ms = ctypes.c_float(0)
            check(
                lib.cuEventElapsedTime(ctypes.byref(disabled_ms), start, stop), "disabled elapsed"
            )
            result["disabled_peer_copy_error_code"] = int(code)
            result["disabled_peer_copy_failed"] = code != CUDA_OK
            if code == CUDA_OK:
                result["disabled_peer_copy_gbs"] = round(
                    BUFFER_BYTES / (disabled_ms.value / 1e3) / 1e9, 3
                )
        finally:

            def _cleanup() -> None:
                check(lib.cuEventDestroy(start), "cuEventDestroy start")
                check(lib.cuEventDestroy(stop), "cuEventDestroy stop")
                check(lib.cuStreamDestroy(stream), "cuStreamDestroy")

            with_ctx(lib, ctx, _cleanup)
            free_under(lib, peer_ctx, src)
            free_under(lib, ctx, dst)
    finally:
        check(lib.cuDevicePrimaryCtxRelease(dev), "cuDevicePrimaryCtxRelease")
        check(lib.cuDevicePrimaryCtxRelease(peer), "cuDevicePrimaryCtxRelease peer")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="print JSON only")
    args = parser.parse_args()

    lib = load_driver()
    check(lib.cuInit(0), "cuInit")
    count = ctypes.c_int(0)
    check(lib.cuDeviceGetCount(ctypes.byref(count)), "cuDeviceGetCount")
    devices = []
    for i in range(count.value):
        dev = ctypes.c_int(0)
        check(lib.cuDeviceGet(ctypes.byref(dev), i), "cuDeviceGet")
        devices.append((i, dev.value, uuid_hex(lib, dev.value)))

    pairs = []
    for i, dev_handle, _ in devices:
        for j, peer_handle, _ in devices:
            if i != j:
                pairs.append(measure_pair(lib, dev_handle, peer_handle))

    payload = {
        "devices": [{"index": i, "handle": h, "uuid": u} for i, h, u in devices],
        "pairs": pairs,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        for pair in pairs:
            if pair.get("can_access_peer"):
                print(
                    f"GPU{pair['from']} -> GPU{pair['to']}: "
                    f"{pair['bandwidth_gbs']} GB/s, latency {pair['latency_us_median']} us, "
                    f"integrity {pair['integrity_ok']}, "
                    f"disabled-copy error {pair['disabled_peer_copy_error_code']}"
                    + (
                        f" ({pair['disabled_peer_copy_gbs']} GB/s fallback)"
                        if "disabled_peer_copy_gbs" in pair
                        else ""
                    )
                )
            else:
                print(f"GPU{pair['from']} -> GPU{pair['to']}: peer access unsupported")
    return 0


if __name__ == "__main__":
    sys.exit(main())
