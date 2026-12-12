#!/usr/bin/env python3
"""Check the canonical Q8_0 × FP32 decode matvec on a Volta GPU."""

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


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("usage: test_volta_matvec_q8.py <volta-q8-matvec.ptx>")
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

    rows, width = 37, 2048
    stride = width + width // 16
    indices = np.arange(rows * width, dtype=np.int32).reshape(rows, width)
    weight_q = (((indices * 29 + indices // width * 11) % 255) - 127).astype(np.int8)
    block_ids = np.arange(rows * (width // 32)).reshape(rows, -1)
    weight_scales = (0.005 + (block_ids % 13) * 0.0005).astype(np.float16)
    packed = np.concatenate(
        (weight_q.view(np.uint8), weight_scales.view(np.uint8).reshape(rows, -1)), axis=1
    )
    activation = (np.sin(np.arange(width, dtype=np.float32) * np.float32(0.017)) * 0.5).astype(
        np.float32
    )
    initial = np.linspace(-0.25, 0.25, rows, dtype=np.float32)

    g = GPU(sys.argv[1], "matvec_q8")
    dw, dx, dout = map(g.upload, (packed, activation, initial))
    g.launch((dw, dx, dout), (rows, width, stride, 1), (rows + 7) // 8)

    block_dots = (
        weight_q.astype(np.int64).reshape(rows, -1, 32)
        * activation.astype(np.float64).reshape(1, -1, 32)
    ).sum(axis=2)
    reference = initial.astype(np.float64) + (block_dots * weight_scales.astype(np.float64)).sum(
        axis=1
    )
    got = g.download_f32(dout, rows)
    abs_error = np.max(np.abs(got - reference))
    relative_error = abs_error / max(float(np.max(np.abs(reference))), 1e-12)
    print(
        f"max_abs_error={abs_error:.8g}; max_rel_error={relative_error:.8g}; rows={rows}; K={width}"
    )
    if not np.allclose(got, reference, rtol=2e-5, atol=2e-3):
        row = int(np.argmax(np.abs(got - reference)))
        print(f"FAIL row={row} got={got[row]:.9g} expected={reference[row]:.9g}")
        return 1
    print("PASS: canonical Q8_0 × FP32 matvec matched independent F64 oracle")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
