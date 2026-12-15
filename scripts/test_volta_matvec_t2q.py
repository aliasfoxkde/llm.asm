#!/usr/bin/env python3
"""Check the extracted canonical DP4A ternary matvec against a CPU oracle."""

import ctypes as C
import sys
import unittest

import numpy as np

try:
    cu: C.CDLL = C.CDLL("libcuda.so.1")
except OSError:
    raise unittest.SkipTest(
        "libcuda.so.1 not available; Volta tests require a CUDA driver"
    ) from None
CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75
CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76


def chk(code: int, action: str) -> None:
    if code == 0:
        return
    name = C.c_char_p()
    cu.cuGetErrorName(code, C.byref(name))
    raise RuntimeError(f"{action} failed: {code} {name.value!r}")


class GPU:
    def __init__(self, ptx_path: str, entry_name: str = "matvec_t2q"):
        device = C.c_int()
        chk(cu.cuInit(0), "cuInit")
        chk(cu.cuDeviceGet(C.byref(device), 0), "cuDeviceGet")
        self.context = C.c_void_p()
        chk(cu.cuDevicePrimaryCtxRetain(C.byref(self.context), device), "retain primary context")
        chk(cu.cuCtxSetCurrent(self.context), "set CUDA context")
        ptx = open(ptx_path, "rb").read() + b"\0"
        log = C.create_string_buffer(16384)
        option_keys = (C.c_int * 2)(5, 6)  # CU_JIT_ERROR_LOG_BUFFER and _SIZE_BYTES
        option_values = (C.c_void_p * 2)(C.cast(log, C.c_void_p), C.c_void_p(len(log)))
        self.module = C.c_void_p()
        result = cu.cuModuleLoadDataEx(C.byref(self.module), ptx, 2, option_keys, option_values)
        if result:
            print(log.value.decode(errors="replace"), file=sys.stderr)
        chk(result, "load PTX module")
        self.function = C.c_void_p()
        chk(
            cu.cuModuleGetFunction(C.byref(self.function), self.module, entry_name.encode()),
            f"resolve {entry_name}",
        )

    def upload(self, array: np.ndarray) -> int:
        array = np.ascontiguousarray(array)
        pointer = C.c_uint64()
        chk(cu.cuMemAlloc_v2(C.byref(pointer), C.c_size_t(array.nbytes)), "allocate device memory")
        chk(
            cu.cuMemcpyHtoD_v2(pointer, array.ctypes.data_as(C.c_void_p), C.c_size_t(array.nbytes)),
            "upload data",
        )
        return pointer.value

    def download_f32(self, pointer: int, count: int) -> np.ndarray:
        output = np.empty(count, dtype=np.float32)
        chk(
            cu.cuMemcpyDtoH_v2(
                output.ctypes.data_as(C.c_void_p), C.c_uint64(pointer), C.c_size_t(output.nbytes)
            ),
            "download output",
        )
        return output

    def launch(
        self, pointers: tuple[int, ...], integers: tuple[int, ...], grid_x: int, grid_y: int = 1
    ) -> None:
        values: list[C.c_uint64 | C.c_uint32] = [C.c_uint64(value) for value in pointers]
        values.extend(C.c_uint32(value) for value in integers)
        parameters = (C.c_void_p * len(values))(
            *(C.cast(C.pointer(value), C.c_void_p) for value in values)
        )
        chk(
            cu.cuLaunchKernel(
                self.function, grid_x, grid_y, 1, 256, 1, 1, 0, None, parameters, None
            ),
            "launch kernel",
        )
        chk(cu.cuCtxSynchronize(), "synchronize kernel")


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("usage: test_volta_matvec_t2q.py <volta-matvec.ptx>")
    major, minor, device = C.c_int(), C.c_int(), C.c_int()
    chk(cu.cuInit(0), "cuInit")
    chk(cu.cuDeviceGet(C.byref(device), 0), "cuDeviceGet")
    for attr, value, label in (
        (CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, major, "major"),
        (CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, minor, "minor"),
    ):
        chk(cu.cuDeviceGetAttribute(C.byref(value), attr, device), f"query CC {label}")
    pci = C.create_string_buffer(32)
    chk(cu.cuDeviceGetPCIBusId(pci, len(pci), device), "query PCI bus id")
    if (major.value, minor.value) != (7, 0):
        raise SystemExit(f"expected CC7.0, got CC{major.value}.{minor.value}")
    print(f"selected visible device 0: CC7.0 PCI {pci.value.decode()}")

    g = GPU(sys.argv[1])
    rows, width = 37, 2048
    stride = width // 4 + width // 16
    indices = np.arange(rows * width, dtype=np.int32).reshape(rows, width)
    codes = ((indices * 13 + indices // width * 7) % 3).astype(np.uint8)
    packed = np.zeros((rows, stride), dtype=np.uint8)
    code_groups = codes.reshape(rows, -1, 4)
    packed[:, : width // 4] = (
        code_groups[:, :, 0]
        | (code_groups[:, :, 1] << 2)
        | (code_groups[:, :, 2] << 4)
        | (code_groups[:, :, 3] << 6)
    )
    wsc = (
        np.float32(0.125)
        + (np.arange(rows * (width // 32)).reshape(rows, -1) % 7) * np.float32(0.03125)
    ).astype(np.float16)
    packed[:, width // 4 :] = wsc.view(np.uint8).reshape(rows, -1)

    q = (((np.arange(width, dtype=np.int32) * 17 + 19) % 255) - 127).astype(np.int8)
    scales = (np.float32(0.003) + (np.arange(width // 32) % 9) * np.float32(0.0005)).astype(
        np.float32
    )
    perm = np.array([(j >> 4) * 16 + (j & 3) * 4 + ((j & 15) >> 2) for j in range(32)])
    q_interleaved = np.empty_like(q).reshape(-1, 32)
    q_interleaved[:, perm] = q.reshape(-1, 32)
    q_flat = q_interleaved.reshape(-1)

    initial = np.linspace(-0.5, 0.5, rows, dtype=np.float32)
    dw, dxq, dxs, dout = map(g.upload, (packed, q_flat, scales, initial))
    g.launch((dw, dxq, dxs, dout), (rows, width, stride, 1), (rows + 31) // 32)

    centered = (codes.astype(np.int32) - 1) * 127
    dot = (centered.reshape(rows, -1, 32) * q.astype(np.int32).reshape(1, -1, 32)).sum(axis=2)
    ref = initial + (dot.astype(np.float64) * (wsc.astype(np.float32) * scales[None, :])).sum(
        axis=1
    )
    got = g.download_f32(dout, rows)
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
