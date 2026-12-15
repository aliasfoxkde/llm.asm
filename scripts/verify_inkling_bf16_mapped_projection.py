#!/usr/bin/env python3
"""Exercise generic BF16 dispatch from a read-only mapped pinned tensor."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
CAPTURE_SHA256 = "421456993055106ce4f9f0053be466152d87119c13911e9c87509fae18600713"
WEIGHT_SHA256 = "045ca8a488127a282aaec4b1d92213a8d3e2b2f9a9699896c39dfb453fc4622e"
CLIP_SHA256 = "cb6821d41d271b25d517209e12934c8291f1435555bc00c35681ecc231ab7ce9"
TENSOR_NAME = "blk.0.attn_rel.weight"
CLIP_NAME = "blk.0.attn_rel_clip.weight"
INPUT_WIDTH = 2304
OUTPUT_ROWS = 384
TOKEN_COUNT = 8
OUTPUT_TOLERANCE = 2e-4
RCUR_TOLERANCE = 5e-5


class OpenFileIdentity(ctypes.Structure):
    _fields_ = [
        ("device", ctypes.c_uint64),
        ("inode", ctypes.c_uint64),
        ("file_size", ctypes.c_uint64),
    ]


class CatalogTensor(ctypes.Structure):
    _fields_ = [
        ("ggml_type_id", ctypes.c_uint32),
        ("rank", ctypes.c_uint32),
        ("dimensions", ctypes.c_uint64 * 2),
        ("tensor_offset", ctypes.c_uint64),
        ("tensor_byte_size", ctypes.c_uint64),
    ]


class TensorRange(ctypes.Structure):
    _fields_ = [
        ("ggml_type_id", ctypes.c_uint32),
        ("rank", ctypes.c_uint32),
        ("dimensions", ctypes.c_uint64 * 2),
        ("tensor_byte_size", ctypes.c_uint64),
        ("first_row", ctypes.c_uint64),
        ("row_count", ctypes.c_uint64),
        ("payload_byte_size", ctypes.c_uint64),
        ("row_payload", ctypes.POINTER(ctypes.c_uint16)),
    ]


class Mapping(ctypes.Structure):
    _fields_ = [
        ("view", TensorRange),
        ("mapping_base", ctypes.c_void_p),
        ("mapping_size", ctypes.c_size_t),
    ]


def parse_tensor_inputs(capture: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from verify_inkling_layer0_relative_projection_capture import parse

    if hashlib.sha256(capture.read_bytes()).hexdigest() != CAPTURE_SHA256:
        raise ValueError("P1.341 capture SHA-256 differs from the pinned trace")
    _, records = parse(capture)
    inputs = np.fromiter(
        (
            float.fromhex(value)
            for value in records["relative_projection_input"]["values_hex"].split(",")
        ),
        dtype=np.float32,
    ).reshape(TOKEN_COUNT, INPUT_WIDTH)
    expected = np.fromiter(
        (
            float.fromhex(value)
            for value in records["relative_projection_output"]["values_hex"].split(",")
        ),
        dtype=np.float32,
    ).reshape(TOKEN_COUNT, OUTPUT_ROWS)
    expected_rcur = np.fromiter(
        (float.fromhex(value) for value in records["rcur_output"]["values_hex"].split(",")),
        dtype=np.float32,
    ).reshape(TOKEN_COUNT, OUTPUT_ROWS)
    if not all(np.isfinite(values).all() for values in (inputs, expected, expected_rcur)):
        raise ValueError("capture contains non-finite projection/callback values")
    return inputs, expected, expected_rcur


def load_catalog(args: argparse.Namespace):
    if args.model is None:
        return None
    from inkling_tensor_views import InklingTensorCatalog

    paths = (args.manifest, args.inventory, args.sidecar, args.role_map)
    if any(path is None for path in paths):
        raise ValueError("model mode requires manifest, inventory, sidecar, and role map")
    return InklingTensorCatalog.from_evidence(*(json.loads(path.read_text()) for path in paths))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapping-library", type=Path, required=True)
    parser.add_argument("--runtime-library", type=Path, required=True)
    parser.add_argument("--clip-library", type=Path)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--payload", type=Path)
    parser.add_argument("--clip-payload", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--inventory", type=Path)
    parser.add_argument("--sidecar", type=Path)
    parser.add_argument("--role-map", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if (args.model is None) == (args.payload is None):
        parser.error("provide exactly one of --model or --payload")

    catalog = load_catalog(args)
    inputs, expected, expected_rcur = parse_tensor_inputs(args.capture)
    mapping_lib = ctypes.CDLL(str(args.mapping_library))
    runtime_lib = ctypes.CDLL(str(args.runtime_library))
    map_rows = mapping_lib.inkling_bf16_map_rows
    map_rows.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(OpenFileIdentity),
        ctypes.POINTER(CatalogTensor),
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.POINTER(Mapping),
    ]
    map_rows.restype = ctypes.c_int
    unmap = mapping_lib.inkling_bf16_unmap
    unmap.argtypes = [ctypes.POINTER(Mapping)]
    unmap.restype = ctypes.c_int
    dispatch = runtime_lib.inkling_bf16_project_batch
    dispatch.argtypes = [
        ctypes.POINTER(TensorRange),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_float),
    ]
    dispatch.restype = ctypes.c_int
    explicit_sse2 = runtime_lib.inkling_bf16_project_batch_sse2
    explicit_sse2.argtypes = dispatch.argtypes
    explicit_sse2.restype = ctypes.c_int
    avx2_available = runtime_lib.inkling_bf16_project_batch8_avx2_nasm_available
    avx2_available.argtypes = []
    avx2_available.restype = ctypes.c_int
    clip_api = None
    clip_lib = None
    if args.clip_library is not None:
        clip_lib = ctypes.CDLL(str(args.clip_library))
        clip_api = clip_lib.inkling_rcur_clip_f32
        clip_api.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint64,
        ]
        clip_api.restype = ctypes.c_int
    elif args.clip_payload is not None:
        parser.error("--clip-payload requires --clip-library")

    reader = None
    source_file = None
    mapped = Mapping()
    try:
        if args.model is not None:
            from inkling_tensor_views import VerifiedTensorPayloads

            reader = VerifiedTensorPayloads(catalog, args.model)
            if reader.source_sha256 != MODEL_SHA256:
                raise ValueError("full GGUF SHA-256 differs from the pinned source")
            fd = reader.fileno()
            before = reader.verify_identity()
            view = catalog.get(TENSOR_NAME)
            if (view.ggml_type_id, view.rank, view.shape, view.byte_size) != (
                30,
                2,
                (INPUT_WIDTH, OUTPUT_ROWS),
                INPUT_WIDTH * OUTPUT_ROWS * 2,
            ):
                raise ValueError("catalog BF16 tensor metadata differs from pinned descriptor")
            mode = "full_gguf_verified_catalog"
            source_sha256 = MODEL_SHA256
            descriptor = CatalogTensor(
                view.ggml_type_id,
                view.rank,
                (ctypes.c_uint64 * 2)(*view.shape),
                view.offset,
                view.byte_size,
            )
            if clip_api is not None:
                clip_view = catalog.get(CLIP_NAME)
                if (
                    clip_view.ggml_type_id,
                    clip_view.rank,
                    clip_view.shape,
                    clip_view.byte_size,
                ) != (0, 2, (16, 24), 16 * 24 * 4):
                    raise ValueError(
                        "catalog F32 clip tensor metadata differs from pinned descriptor"
                    )
                clip_bytes = reader.read_range(CLIP_NAME, 0, clip_view.byte_size)
                if hashlib.sha256(clip_bytes).hexdigest() != CLIP_SHA256:
                    raise ValueError("mapped GGUF clip tensor SHA-256 differs from P1.342")
        else:
            source_file = args.payload.open("rb")
            hasher = hashlib.sha256()
            while chunk := source_file.read(8 << 20):
                hasher.update(chunk)
            payload_hash = hasher.hexdigest()
            if payload_hash != WEIGHT_SHA256:
                raise ValueError("extracted BF16 payload SHA-256 differs from P1.342")
            source_file.seek(0)
            before = os.fstat(source_file.fileno())
            mode = "previously_verified_tensor_payload"
            source_sha256 = payload_hash
            descriptor = CatalogTensor(
                30,
                2,
                (ctypes.c_uint64 * 2)(INPUT_WIDTH, OUTPUT_ROWS),
                0,
                INPUT_WIDTH * OUTPUT_ROWS * 2,
            )
            if clip_api is not None:
                if args.clip_payload is None:
                    raise ValueError("payload mode with clip callback requires --clip-payload")
                clip_bytes = args.clip_payload.read_bytes()
                if (
                    len(clip_bytes) != 16 * 24 * 4
                    or hashlib.sha256(clip_bytes).hexdigest() != CLIP_SHA256
                ):
                    raise ValueError("F32 clip payload differs from the pinned P1.342 tensor")

        if args.payload is not None:
            fd = source_file.fileno()  # type: ignore[union-attr]
        if source_file is not None:
            before = os.fstat(fd)
        identity = OpenFileIdentity(before.st_dev, before.st_ino, before.st_size)
        if (
            map_rows(
                fd,
                ctypes.byref(identity),
                ctypes.byref(descriptor),
                0,
                OUTPUT_ROWS,
                ctypes.byref(mapped),
            )
            != 0
        ):
            raise RuntimeError("C binder rejected verified BF16 source descriptor")
        if (
            not mapped.mapping_base
            or not mapped.view.row_payload
            or mapped.view.row_count != OUTPUT_ROWS
            or mapped.view.payload_byte_size != INPUT_WIDTH * OUTPUT_ROWS * 2
        ):
            raise AssertionError("mapped view dimensions/ownership differ from catalog")

        dispatch_output = np.full((TOKEN_COUNT, OUTPUT_ROWS), np.nan, dtype=np.float32)
        sse2_output = np.full_like(dispatch_output, np.nan)
        input_ptr = inputs.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        dispatch_ptr = dispatch_output.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        sse2_ptr = sse2_output.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        if (
            dispatch(ctypes.byref(mapped.view), input_ptr, INPUT_WIDTH, TOKEN_COUNT, dispatch_ptr)
            != 0
        ):
            raise RuntimeError("generic batch dispatch rejected mapped view")
        if (
            explicit_sse2(ctypes.byref(mapped.view), input_ptr, INPUT_WIDTH, TOKEN_COUNT, sse2_ptr)
            != 0
        ):
            raise RuntimeError("explicit SSE2 fallback rejected mapped view")
        after = reader.verify_identity() if reader is not None else os.fstat(fd)
        if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
            after.st_dev,
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
        ):
            raise RuntimeError("source file identity changed during mapped projection")
        if not np.isfinite(dispatch_output).all() or not np.isfinite(sse2_output).all():
            raise AssertionError("mapped projection produced non-finite outputs")
        dispatch_error = float(np.max(np.abs(dispatch_output - expected)))
        sse2_error = float(np.max(np.abs(sse2_output - expected)))
        if dispatch_error > OUTPUT_TOLERANCE or sse2_error > OUTPUT_TOLERANCE:
            raise AssertionError("mapped dispatch/SSE2 outputs exceed pinned upstream tolerance")
        if not np.array_equal(dispatch_output, sse2_output) and avx2_available() == 0:
            raise AssertionError("SSE2-only host dispatch differs from explicit SSE2")
        rcur_error = None
        if clip_api is not None:
            scales = np.frombuffer(clip_bytes, dtype="<f4").copy()
            callback_output = np.full((TOKEN_COUNT, OUTPUT_ROWS), np.nan, dtype=np.float32)
            scale_ptr = scales.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            callback_ptr = callback_output.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            if (
                clip_api(
                    dispatch_ptr,
                    dispatch_output.size,
                    scale_ptr,
                    scales.size,
                    TOKEN_COUNT,
                    8.0,
                    callback_ptr,
                    callback_output.size,
                )
                != 0
            ):
                raise RuntimeError("layer-0 clip/Rcur callback rejected mapped projection")
            if not np.isfinite(callback_output).all():
                raise AssertionError("layer-0 clipping callback produced non-finite values")
            rcur_error = float(np.max(np.abs(callback_output - expected_rcur)))
            if rcur_error > RCUR_TOLERANCE:
                raise AssertionError("layer-0 clipping callback exceeds pinned Rcur tolerance")
        result = {
            "task": "P1.363" if rcur_error is not None else "P1.362",
            "source_mode": mode,
            "source_sha256": source_sha256,
            "capture_sha256": CAPTURE_SHA256,
            "tensor": TENSOR_NAME,
            "tensor_type_id": 30,
            "shape": [INPUT_WIDTH, OUTPUT_ROWS],
            "mapped_bytes": INPUT_WIDTH * OUTPUT_ROWS * 2,
            "tokens": TOKEN_COUNT,
            "projection_values": TOKEN_COUNT * OUTPUT_ROWS,
            "dispatch_vs_upstream_max_absolute_error": dispatch_error,
            "sse2_vs_upstream_max_absolute_error": sse2_error,
            "dispatch_sse2_exact_match": bool(np.array_equal(dispatch_output, sse2_output)),
            "avx2_nasm_available": bool(avx2_available()),
            "rcur_callback_values": 0 if rcur_error is None else TOKEN_COUNT * OUTPUT_ROWS,
            "rcur_callback_max_absolute_error": rcur_error,
            "source_stat_stable_during_call": True,
            "gpu_compute": False,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
        task_id = "P1.363" if rcur_error is not None else "P1.362"
        print(
            f"PASS {task_id} mapped BF16 projection: {mode}; "
            f"dispatch max error {dispatch_error:.8g}; SSE2 max error {sse2_error:.8g}"
            + ("" if rcur_error is None else f"; Rcur max error {rcur_error:.8g}")
        )
    finally:
        if mapped.mapping_base and unmap(ctypes.byref(mapped)) != 0:
            raise RuntimeError("failed to release BF16 mapped view")
        if reader is not None:
            reader.close()
        elif source_file is not None:
            source_file.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
