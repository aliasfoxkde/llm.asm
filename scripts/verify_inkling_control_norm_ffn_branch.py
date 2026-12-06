#!/usr/bin/env python3
"""Run computed C control/RMS/norm values directly through the C FFN branch."""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from audit_inkling_control_norm_join import audit as audit_control_norm
from inkling_tensor_views import InklingTensorCatalog, VerifiedTensorPayloads
from verify_inkling_ffn_branch_harness import sha256
from verify_inkling_ffn_branch_harness import validate as validate_ffn_branch
from verify_inkling_ffn_multivisit_mix import MODEL_SHA256, REVISION
from verify_inkling_ffn_multivisit_mix import parse as parse_mix
from verify_inkling_ffn_norm_capture import parse as parse_rms
from verify_inkling_ffn_norm_weight_capture import parse as parse_weight

CONTROL_TRACE_SHA256 = "790953c29a9f68d559b549919f3e74517f0d24ddf96f89ccbb6e6c88776b7635"
RMS_TRACE_SHA256 = "e5912b72b7e2a6abb15297d695c4d56b40f5ef5a053dd2b8deb18a815891c1ca"
WEIGHT_TRACE_SHA256 = "61ffd8c58dc276b0d037617042470892751977cb21759d9cde83b2901b06f359"
ELEMENTS = 2304 * 8
EPSILON = 1e-6


def load_catalog_norm_weight(model: Path) -> tuple[np.ndarray, dict]:
    root = Path(__file__).resolve().parents[1]
    evidence = root / "docs/history/evidence"
    catalog = InklingTensorCatalog.from_evidence(
        json.loads((evidence / "2026-12-04-inkling-model-manifest.json").read_text()),
        json.loads((evidence / "2026-12-04-t5500-inkling-iq3s-runtime-tensors.json").read_text()),
        json.loads((evidence / "2026-12-05-p1-132-inkling-sidecar-v1.json").read_text()),
        json.loads((evidence / "2026-12-05-p1-122-inkling-tensor-role-map.json").read_text()),
    )
    view = catalog.get("blk.11.ffn_norm.weight")
    if view.ggml_type_id != 0 or view.rank != 1 or view.shape != (2304,) or view.byte_size != 2304 * 4:
        raise ValueError("FFN norm weight catalog descriptor mismatch")
    with VerifiedTensorPayloads(catalog, str(model)) as reader:
        payload = reader.read_range(view.name, 0, view.byte_size)
    if len(payload) != view.byte_size:
        raise ValueError("FFN norm weight payload length differs")
    weight = np.frombuffer(payload, dtype="<f4").copy()
    return weight, {
        "name": view.name,
        "ggml_type_id": view.ggml_type_id,
        "rank": view.rank,
        "gguf_shape": list(view.shape),
        "offset": view.offset,
        "byte_size": view.byte_size,
        "payload_sha256": hashlib.sha256(payload).hexdigest(),
    }


def load_catalog_state_mix_query(model: Path) -> tuple[np.ndarray, dict]:
    root = Path(__file__).resolve().parents[1]
    evidence = root / "docs/history/evidence"
    catalog = InklingTensorCatalog.from_evidence(
        json.loads((evidence / "2026-12-04-inkling-model-manifest.json").read_text()),
        json.loads((evidence / "2026-12-04-t5500-inkling-iq3s-runtime-tensors.json").read_text()),
        json.loads((evidence / "2026-12-05-p1-132-inkling-sidecar-v1.json").read_text()),
        json.loads((evidence / "2026-12-05-p1-122-inkling-tensor-role-map.json").read_text()),
    )
    view = catalog.get("blk.11.ffn_res_query.weight")
    if view.ggml_type_id != 0 or view.rank != 1 or view.shape != (2304,) or view.byte_size != 2304 * 4:
        raise ValueError("state-mix query catalog descriptor mismatch")
    with VerifiedTensorPayloads(catalog, str(model)) as reader:
        payload = reader.read_range(view.name, 0, view.byte_size)
    if len(payload) != view.byte_size:
        raise ValueError("state-mix query payload length differs")
    query = np.frombuffer(payload, dtype="<f4").copy()
    return query, {
        "name": view.name,
        "ggml_type_id": view.ggml_type_id,
        "rank": view.rank,
        "gguf_shape": list(view.shape),
        "offset": view.offset,
        "byte_size": view.byte_size,
        "payload_sha256": hashlib.sha256(payload).hexdigest(),
    }


def ptr(values: np.ndarray):
    return values.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def build_control_norm(directory: Path) -> ctypes.CDLL:
    root = Path(__file__).resolve().parents[1]
    library_path = directory / "libinkling_control_norm.so"
    subprocess.run(
        [
            "cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
            "-ffp-contract=off", "-fno-tree-vectorize", "-march=x86-64",
            "-mno-avx", "-mno-avx2", "-mno-fma", "-mno-f16c", "-fPIC",
            "-shared", str(root / "shared/inkling_control.c"),
            str(root / "shared/inkling_norm.c"),
            str(root / "shared/inkling_state_mix.c"),
            str(root / "shared/inkling_state_mix_avx2.c"),
            "-lm", "-o", str(library_path),
        ],
        check=True,
    )
    baseline_object = directory / "inkling_state_mix_baseline.o"
    subprocess.run(
        [
            "cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
            "-ffp-contract=off", "-fno-tree-vectorize", "-march=x86-64",
            "-mno-avx", "-mno-avx2", "-mno-fma", "-mno-f16c", "-c",
            str(root / "shared/inkling_state_mix.c"), "-o", str(baseline_object),
        ],
        check=True,
    )
    subprocess.run(
        ["python3", str(root / "scripts/audit_isa.py"), "--no-avx", str(baseline_object)],
        check=True,
    )
    library = ctypes.CDLL(str(library_path))
    fptr = ctypes.POINTER(ctypes.c_float)
    library.inkling_control_apply.argtypes = [fptr, fptr, fptr, fptr, ctypes.c_uint64, fptr]
    library.inkling_control_apply.restype = ctypes.c_int
    library.inkling_rms_norm_apply.argtypes = [fptr, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_float, fptr]
    library.inkling_rms_norm_apply.restype = ctypes.c_int
    library.inkling_norm_weight_apply.argtypes = [fptr, fptr, ctypes.c_uint64, ctypes.c_uint64, fptr]
    library.inkling_norm_weight_apply.restype = ctypes.c_int
    library.inkling_state_mix_apply.argtypes = [
        fptr, fptr, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        fptr, fptr, fptr,
    ]
    library.inkling_state_mix_apply.restype = ctypes.c_int
    return library


def validate(
    model: Path,
    control_trace: Path,
    rms_trace: Path,
    weight_trace: Path,
    convolution_library: Path,
    normalized_trace: Path,
    gate_trace: Path,
    situ_trace: Path,
    down_trace: Path,
    aggregate_trace: Path,
    topk_trace: Path,
    convolution_traces: list[Path],
) -> dict:
    if sha256(model) != MODEL_SHA256:
        raise ValueError("pinned model hash mismatch")
    for path, expected in (
        (control_trace, CONTROL_TRACE_SHA256),
        (rms_trace, RMS_TRACE_SHA256),
        (weight_trace, WEIGHT_TRACE_SHA256),
    ):
        if sha256(path) != expected:
            raise ValueError(f"pinned controller/RMS trace hash mismatch: {path}")

    mix_meta, mix_visits = parse_mix(control_trace, "inkling-ffn-control-capture-v2")
    rms_meta, rms_visits = parse_rms(rms_trace, "inkling-ffn-norm-capture-v1")
    weight_meta, weight_visits = parse_weight(weight_trace, "inkling-ffn-norm-weight-capture-v1")
    for metadata in (mix_meta, rms_meta, weight_meta):
        if metadata.get("source_revision") != REVISION or metadata.get("prompt_token_count") != "8":
            raise ValueError("controller/RMS source or prompt mismatch")
    if set(mix_visits) != {"29", "41"} or set(rms_visits) != {"11", "29", "41"} or set(weight_visits) != {"11", "29", "41"}:
        raise ValueError("controller/RMS visit set mismatch")
    join = audit_control_norm(model, control_trace, rms_trace)
    catalog_weight, weight_descriptor = load_catalog_norm_weight(model)
    catalog_query, query_descriptor = load_catalog_state_mix_query(model)

    overrides: dict[str, np.ndarray] = {}
    stage_results = []
    with tempfile.TemporaryDirectory(prefix="p1-269-control-norm-") as temp:
        lib = build_control_norm(Path(temp))
        for slot in ("29", "41"):
            visit = mix_visits[slot]
            scores = np.empty(8 * 3, dtype=np.float32)
            probabilities = np.empty_like(scores)
            mixed_cur = np.empty(ELEMENTS, dtype=np.float32)
            captured_query = visit["query"]["values"]
            if catalog_query.tobytes() != captured_query.tobytes():
                raise AssertionError(f"catalog query differs from captured query at slot {slot}")
            if lib.inkling_state_mix_apply(
                ptr(visit["normalized_state_stack"]["values"]),
                ptr(catalog_query), 8, 3, 2304,
                ptr(scores), ptr(probabilities), ptr(mixed_cur),
            ):
                raise ValueError(f"C state mix rejected slot {slot}")
            if probabilities.tobytes() != visit["probabilities"]["values"].tobytes():
                raise AssertionError(f"C state-mix probabilities differ at slot {slot}")
            if mixed_cur.tobytes() != visit["mix_output"]["values"].tobytes():
                raise AssertionError(f"C weighted state mix differs at slot {slot}")
            inputs = [mixed_cur, *(
                visit[name]["values"].copy()
                for name in ("forget_gate", "gain_gate", "message")
            )]
            control = np.empty(ELEMENTS, dtype=np.float32)
            if lib.inkling_control_apply(*(ptr(value) for value in inputs), ELEMENTS, ptr(control)):
                raise ValueError(f"C controller rejected slot {slot}")
            if control.tobytes() != visit["control_output"]["values"].tobytes():
                raise AssertionError(f"C controller differs from upstream output at slot {slot}")
            if control.tobytes() != rms_visits[slot]["roles"]["norm_input"]["values"].tobytes():
                raise AssertionError(f"C controller output differs from RMS input at slot {slot}")

            normalized = np.empty(ELEMENTS, dtype=np.float32)
            if lib.inkling_rms_norm_apply(ptr(control), 8, 2304, EPSILON, ptr(normalized)):
                raise ValueError(f"C RMS rejected slot {slot}")
            expected_norm = rms_visits[slot]["roles"]["norm_output"]["values"]
            if normalized.tobytes() != expected_norm.tobytes():
                raise AssertionError(f"C RMS differs from upstream output at slot {slot}")

            captured_weight = weight_visits[slot]["roles"]["norm_weight"]["values"]
            if catalog_weight.tobytes() != captured_weight.tobytes():
                raise AssertionError(f"catalog norm weight differs from P1.226 capture at slot {slot}")
            weight = catalog_weight
            weighted = np.empty(ELEMENTS, dtype=np.float32)
            if lib.inkling_norm_weight_apply(ptr(normalized), ptr(weight), ELEMENTS, 2304, ptr(weighted)):
                raise ValueError(f"C norm weight rejected slot {slot}")
            expected_weighted = weight_visits[slot]["roles"]["weighted_output"]["values"]
            if weighted.tobytes() != expected_weighted.tobytes():
                raise AssertionError(f"C learned-weight output differs from upstream at slot {slot}")
            overrides[slot] = weighted
            stage_results.append({
                "state_slot": int(slot),
                "control_elements": ELEMENTS,
                "rms_elements": ELEMENTS,
                "weighted_elements": ELEMENTS,
                "control_bitwise": True,
                "rms_bitwise": True,
                "weighted_bitwise": True,
                "catalog_query_bitwise": True,
            })

    # The first visit has no loop-control transition; retain its independently pinned P1.226 input.
    overrides["11"] = weight_visits["11"]["roles"]["weighted_output"]["values"].copy()
    branch = validate_ffn_branch(
        model,
        convolution_library,
        normalized_trace,
        gate_trace,
        situ_trace,
        down_trace,
        aggregate_trace,
        topk_trace,
        convolution_traces,
        normalized_overrides=overrides,
    )
    return {
        "task": "P1.279",
        "model_sha256": MODEL_SHA256,
        "c_control_rms_weight_visits": stage_results,
        "catalog_bound_norm_weight": weight_descriptor,
        "catalog_bound_state_mix_query": query_descriptor,
        "control_to_rms_join": join,
        "cpu_ffn_branch": branch,
        "computed_normalized_arrays_used_by_projection": True,
        "full_layer_graph_claim": False,
        "full_runtime_claim": False,
        "performance_claim": False,
        "gpu_claim": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--control-trace", type=Path, required=True)
    parser.add_argument("--rms-trace", type=Path, required=True)
    parser.add_argument("--weight-trace", type=Path, required=True)
    parser.add_argument("--convolution-library", type=Path, required=True)
    parser.add_argument("--normalized-trace", type=Path, required=True)
    parser.add_argument("--gate-trace", type=Path, required=True)
    parser.add_argument("--situ-trace", type=Path, required=True)
    parser.add_argument("--down-trace", type=Path, required=True)
    parser.add_argument("--aggregate-trace", type=Path, required=True)
    parser.add_argument("--topk-trace", type=Path, required=True)
    parser.add_argument("--convolution-traces", type=Path, nargs=3, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = validate(
        args.model, args.control_trace, args.rms_trace, args.weight_trace,
        args.convolution_library, args.normalized_trace, args.gate_trace,
        args.situ_trace, args.down_trace, args.aggregate_trace, args.topk_trace,
        args.convolution_traces,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS computed C controller/RMS/weight outputs through the CPU C FFN branch")


if __name__ == "__main__":
    main()
