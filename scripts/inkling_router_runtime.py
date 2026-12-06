"""Validation adapter for baseline C router matrix-vector products."""
from __future__ import annotations

import ctypes
import hashlib
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from verify_inkling_ffn_router_capture import (
    EXPERTS,
    INPUTS,
    MODEL_SHA256,
    SOURCE_REVISION,
    TOKENS,
    parse,
)

TRACE_SHA256 = "1239dea637233dbe3cbad00d369e46a490d7cdece9affbdeed45a2407926430b"
SLOTS = ("11", "29", "41")
TOLERANCE = 1e-5


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_router_logits(
    root: Path, trace: Path, activations: dict[str, np.ndarray],
    weights: np.ndarray, descriptor: dict,
) -> dict:
    if sha256(trace) != TRACE_SHA256:
        raise ValueError("P1.228 trace hash mismatch")
    metadata, visits = parse(trace, "inkling-ffn-router-capture-v1", True)
    if (metadata.get("source_revision") != SOURCE_REVISION or
        metadata.get("prompt_token_count") != str(TOKENS) or
        set(visits) != set(SLOTS) or set(activations) != set(SLOTS)):
        raise ValueError("router reference or activation visit metadata differs")
    weights = np.ascontiguousarray(weights, dtype=np.float32).reshape(EXPERTS, INPUTS)

    with tempfile.TemporaryDirectory(prefix="p1-299-router-matvec-") as temp:
        temp_path = Path(temp)
        library_path = temp_path / "libinkling_f32_matvec.so"
        subprocess.run(
            [
                "cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                "-ffp-contract=off", "-fno-tree-vectorize", "-march=x86-64",
                "-mno-avx", "-mno-avx2", "-mno-fma", "-mno-f16c",
                "-DINKLING_FORCE_SCALAR", "-fPIC", "-shared",
                str(root / "shared/inkling_f32_matvec.c"), "-lm", "-o",
                str(library_path),
            ],
            check=True,
        )
        subprocess.run(
            ["python3", str(root / "scripts/audit_isa.py"), "--no-avx", str(library_path)],
            check=True,
        )
        library = ctypes.CDLL(str(library_path))
        function = library.inkling_f32_matvec_apply
        pointer = ctypes.POINTER(ctypes.c_float)
        function.argtypes = [pointer, pointer, ctypes.c_uint64, ctypes.c_uint64, pointer]
        function.restype = ctypes.c_int
        results = []
        for slot in SLOTS:
            activation = np.ascontiguousarray(activations[slot], dtype=np.float32).reshape(TOKENS, INPUTS)
            reference = visits[slot]["roles"]["router_logits"]["values"].reshape(TOKENS, EXPERTS)
            computed = np.empty((TOKENS, EXPERTS), dtype=np.float32)
            for token in range(TOKENS):
                status = function(
                    weights.ctypes.data_as(pointer),
                    activation[token].ctypes.data_as(pointer),
                    EXPERTS, INPUTS,
                    computed[token].ctypes.data_as(pointer),
                )
                if status:
                    raise ValueError(f"baseline C router matvec rejected slot {slot}, token {token}: {status}")
            errors = np.abs(computed.astype(np.float64) - reference.astype(np.float64))
            max_error = float(errors.max())
            rms_error = float(np.sqrt(np.mean(errors**2)))
            if max_error > TOLERANCE:
                raise AssertionError(f"router logits error at slot {slot}: {max_error} > {TOLERANCE}")
            results.append({
                "state_slot": int(slot),
                "logits": TOKENS * EXPERTS,
                "input_activation_source": "computed branch activation",
                "catalog_router_weight": "blk.11.ffn_gate_inp.weight",
                "max_abs_error": max_error,
                "rms_error": rms_error,
                "tolerance": TOLERANCE,
                "within_tolerance": True,
            })

    return {
        "model_sha256": MODEL_SHA256,
        "source_revision": SOURCE_REVISION,
        "reference_trace_sha256": TRACE_SHA256,
        "catalog_weight": descriptor,
        "kernel": "baseline scalar C F32 matvec; F64 accumulation of exact F32 products",
        "visits": results,
        "probabilities_and_selection_bias_computed": False,
        "full_runtime_claim": False,
        "gpu_claim": False,
        "performance_claim": False,
    }
