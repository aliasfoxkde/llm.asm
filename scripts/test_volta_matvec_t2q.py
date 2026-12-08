#!/usr/bin/env python3
"""Check the extracted canonical DP4A ternary matvec against a CPU oracle."""

import ctypes as C
import sys

import numpy as np

from test_ptx import GPU, P, chk, cu


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("usage: test_volta_matvec_t2q.py <volta-matvec.ptx>")
    major, minor, device = C.c_int(), C.c_int(), C.c_int()
    chk(cu.cuInit(0), "cuInit")
    chk(cu.cuDeviceGet(C.byref(device), 0), "cuDeviceGet")
    for attr, value, label in ((75, major, "major"), (76, minor, "minor")):
        chk(cu.cuDeviceGetAttribute(C.byref(value), attr, device), f"query CC {label}")
    pci = C.create_string_buffer(32)
    chk(cu.cuDeviceGetPCIBusId(pci, len(pci), device), "query PCI bus id")
    if (major.value, minor.value) != (7, 0):
        raise SystemExit(f"expected CC7.0, got CC{major.value}.{minor.value}")
    print(f"selected visible device 0: CC7.0 PCI {pci.value.decode()}")

    g = GPU([sys.argv[1]])
    rows, width = 37, 2048
    stride = width // 4 + width // 16
    indices = np.arange(rows * width, dtype=np.int32).reshape(rows, width)
    codes = ((indices * 13 + indices // width * 7) % 3).astype(np.uint8)
    packed = np.zeros((rows, stride), dtype=np.uint8)
    code_groups = codes.reshape(rows, -1, 4)
    packed[:, :width // 4] = (
        code_groups[:, :, 0]
        | (code_groups[:, :, 1] << 2)
        | (code_groups[:, :, 2] << 4)
        | (code_groups[:, :, 3] << 6)
    )
    wsc = (np.float32(0.125) + (np.arange(rows * (width // 32)).reshape(rows, -1) % 7) * np.float32(0.03125)).astype(np.float16)
    packed[:, width // 4:] = wsc.view(np.uint8).reshape(rows, -1)

    q = (((np.arange(width, dtype=np.int32) * 17 + 19) % 255) - 127).astype(np.int8)
    scales = (np.float32(0.003) + (np.arange(width // 32) % 9) * np.float32(0.0005)).astype(np.float32)
    perm = np.array([(j >> 4) * 16 + (j & 3) * 4 + ((j & 15) >> 2) for j in range(32)])
    q_interleaved = np.empty_like(q).reshape(-1, 32)
    q_interleaved[:, perm] = q.reshape(-1, 32)
    q_interleaved = q_interleaved.reshape(-1)

    initial = np.linspace(-0.5, 0.5, rows, dtype=np.float32)
    dw, dxq, dxs, dout = g.up(packed), g.up(q_interleaved), g.up(scales), g.up(initial)
    g.mv_launch(rows, P(dw), P(dxq), P(dxs), P(dout), rows, width, stride, 1)

    centered = (codes.astype(np.int32) - 1) * 127
    dot = (centered.reshape(rows, -1, 32) * q.astype(np.int32).reshape(1, -1, 32)).sum(axis=2)
    ref = initial + (dot.astype(np.float64) * (wsc.astype(np.float32) * scales[None, :])).sum(axis=1)
    got = g.down(dout, rows)
    error = np.max(np.abs(got - ref.astype(np.float32)))
    print(f"max_abs_error={error:.8g}; rows={rows}; K={width}; tail_rows={rows % 32}")
    if not np.allclose(got, ref, rtol=2e-6, atol=2e-5):
        bad = int(np.argmax(np.abs(got - ref)))
        print(f"FAIL row={bad} got={got[bad]:.9g} expected={ref[bad]:.9g}")
        return 1
    print("PASS: canonical DP4A matvec matched independent ternary/Q8 oracle")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
