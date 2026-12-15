#!/usr/bin/env python3
"""Check the canonical batched DP4A ternary matmul on a Volta GPU."""

import ctypes as C
import sys

import numpy as np
from test_volta_matvec_t2q import (
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
    GPU,
    chk,
    cu,
)


def pack_codes(codes: np.ndarray) -> np.ndarray:
    groups = codes.reshape(codes.shape[0], -1, 4)
    packed = np.zeros((codes.shape[0], codes.shape[1] // 4 + codes.shape[1] // 16), np.uint8)
    packed[:, : codes.shape[1] // 4] = (
        groups[:, :, 0] | (groups[:, :, 1] << 2) | (groups[:, :, 2] << 4) | (groups[:, :, 3] << 6)
    )
    return packed


def interleave(q: np.ndarray) -> np.ndarray:
    width = q.shape[-1]
    perm = np.array([(j >> 4) * 16 + (j & 3) * 4 + ((j & 15) >> 2) for j in range(32)])
    result = np.empty_like(q).reshape(-1, 32)
    result[:, perm] = q.reshape(-1, 32)
    return result.reshape(-1, width)


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("usage: test_volta_matmul_t2q.py <volta-matmul.ptx>")
    major, minor, device = C.c_int(), C.c_int(), C.c_int()
    chk(cu.cuInit(0), "cuInit")
    chk(cu.cuDeviceGet(C.byref(device), 0), "cuDeviceGet")
    chk(
        cu.cuDeviceGetAttribute(
            C.byref(major), CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device
        ),
        "query CC major",
    )
    chk(
        cu.cuDeviceGetAttribute(
            C.byref(minor), CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device
        ),
        "query CC minor",
    )
    pci = C.create_string_buffer(32)
    chk(cu.cuDeviceGetPCIBusId(pci, len(pci), device), "query PCI bus id")
    if (major.value, minor.value) != (7, 0):
        raise SystemExit(f"expected CC7.0, got CC{major.value}.{minor.value}")
    print(f"selected visible device 0: CC7.0 PCI {pci.value.decode()}")

    rows, tokens, width = 37, 3, 2048
    stride = width // 4 + width // 16
    index = np.arange(rows * width, dtype=np.int32).reshape(rows, width)
    codes = ((index * 13 + index // width * 7) % 3).astype(np.uint8)
    packed = pack_codes(codes)
    block_ids = np.arange(rows * (width // 32)).reshape(rows, -1)
    weight_scales = (0.125 + (block_ids % 7) * 0.03125).astype(np.float16)
    packed[:, width // 4 :] = weight_scales.view(np.uint8).reshape(rows, -1)

    q = np.stack(
        [
            (((np.arange(width, dtype=np.int32) * (17 + token * 2) + 19) % 255) - 127)
            for token in range(tokens)
        ]
    ).astype(np.int8)
    activation_scales = np.stack(
        [0.003 + (np.arange(width // 32) % 9) * 0.0005 + token * 0.0001 for token in range(tokens)]
    ).astype(np.float32)
    initial = np.linspace(-0.5, 0.5, tokens * rows, dtype=np.float32).reshape(tokens, rows)
    g = GPU(sys.argv[1], "matmul_t2q")
    dw, dxq, dxs, dout = map(g.upload, (packed, interleave(q), activation_scales, initial))
    g.launch(
        (dw, dxq, dxs, dout),
        (rows, width, stride, 1, tokens, rows),
        (tokens + 7) // 8,
        (rows + 31) // 32,
    )

    centered = (codes.astype(np.int32) - 1) * 127
    reference = np.empty((tokens, rows), dtype=np.float64)
    for token in range(tokens):
        dots = (centered.reshape(rows, -1, 32) * q[token].astype(np.int32).reshape(1, -1, 32)).sum(
            axis=2
        )
        reference[token] = initial[token] + (
            dots.astype(np.float64)
            * (weight_scales.astype(np.float32) * activation_scales[token][None, :])
        ).sum(axis=1)
    got = g.download_f32(dout, tokens * rows).reshape(tokens, rows)
    error = np.max(np.abs(got - reference.astype(np.float32)))
    print(
        f"max_abs_error={error:.8g}; tokens={tokens}; rows={rows}; K={width}; tail_rows={rows % 32}"
    )
    if not np.allclose(got, reference, rtol=2e-6, atol=2e-5):
        fail_token, fail_row = np.unravel_index(np.argmax(np.abs(got - reference)), got.shape)
        print(
            f"FAIL token={fail_token} row={fail_row} got={got[fail_token, fail_row]:.9g} expected={reference[fail_token, fail_row]:.9g}"
        )
        return 1
    print("PASS: canonical DP4A batched matmul matched independent ternary/Q8 oracle")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
