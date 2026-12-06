"""Validate actual IQ3_XXS gate/up rows against a pinned CPU graph capture."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

from ggml_q8_k import quantize_q8_k
from gguf_q2_to_asmbin import GGML_IQ3_XXS, GGUF
from verify_inkling_ffn_gate_up_input_capture import (
    INPUT_WIDTH,
    MODEL_SHA256,
    SLOTS,
    SOURCE_REVISION,
    TOKENS,
    parse,
)

TRACE_SHA256 = "3782a746e1859e10a48256199c18b310dd9eb85ed746cb4172d9409368227c71"
EXPERT_COUNT = 128
ROWS_TO_CHECK = (0, 1, 127, 575, 1151, 2303)
ATOL = 1e-5


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_operator(directory: Path) -> ctypes.CDLL:
    root = Path(__file__).resolve().parents[1]
    library = directory / "libinkling_iq3_xxs_q8_k.so"
    subprocess.run(
        [
            "cc",
            "-std=c11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-Werror",
            "-fno-tree-vectorize",
            "-mno-avx",
            "-mno-avx2",
            "-mno-fma",
            "-mno-f16c",
            "-shared",
            "-fPIC",
            str(root / "shared/inkling_iq3_xxs_q8_k_runtime.c"),
            "-o",
            str(library),
        ],
        check=True,
    )
    operator = ctypes.CDLL(str(library))
    function = operator.inkling_iq3_xxs_q8_k_row_dot
    function.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_float),
    ]
    function.restype = ctypes.c_int
    return operator


def validate(model: Path, trace: Path) -> dict[str, object]:
    model_hash = sha256(model)
    if model_hash != MODEL_SHA256:
        raise ValueError("pinned Inkling model SHA-256 mismatch")
    if sha256(trace) != TRACE_SHA256:
        raise ValueError("P1.244 gate/up input trace hash mismatch")
    metadata, visits = parse(trace, "inkling-ffn-gate-up-input-capture-v1")
    if (
        metadata.get("source_revision") != SOURCE_REVISION
        or metadata.get("prompt_token_count") != str(TOKENS)
        or metadata.get("state_slots") != ",".join(SLOTS)
        or set(visits) != set(SLOTS)
    ):
        raise ValueError("pinned P1.244 graph trace contract mismatch")

    gguf = GGUF(str(model))
    try:
        tensor = gguf.tensors.get("blk.11.ffn_gate_up_exps.weight")
        expected_nbytes = EXPERT_COUNT * INPUT_WIDTH * INPUT_WIDTH // 256 * 98
        if (
            tensor is None
            or tensor["type"] != GGML_IQ3_XXS
            or tensor["shape"] != (EXPERT_COUNT, INPUT_WIDTH, INPUT_WIDTH)
            or tensor["nbytes"] != expected_nbytes
        ):
            raise ValueError("pinned IQ3_XXS weight tensor contract mismatch")

        slot = SLOTS[0]
        roles = visits[slot]["roles"]
        activation = roles["gate_up_activation_input"]["values"].reshape(
            TOKENS, INPUT_WIDTH
        )
        expert_ids = roles["selected_experts"]["values"].reshape(TOKENS, 8)
        projection = roles["gate_up_projection"]["values"].reshape(
            8, TOKENS, INPUT_WIDTH
        )
        token_index = 0
        route_index = 0
        expert = int(expert_ids[token_index, route_index])
        packed_activation = quantize_q8_k(activation[token_index])
        activation_payload_sha256 = hashlib.sha256(packed_activation).hexdigest()
        blocks_per_row = INPUT_WIDTH // 256
        row_bytes = blocks_per_row * 98
        operator_result = []

        with tempfile.TemporaryDirectory(prefix="p1-246-iq3-xxs-") as temp:
            function = build_operator(Path(temp)).inkling_iq3_xxs_q8_k_row_dot
            for output_row in ROWS_TO_CHECK:
                row_offset = (expert * INPUT_WIDTH + output_row) * row_bytes
                gguf.f.seek(tensor["start"] + row_offset)
                weight_row = gguf.f.read(row_bytes)
                if len(weight_row) != row_bytes:
                    raise ValueError("truncated IQ3_XXS row payload")
                actual = ctypes.c_float()
                status = function(
                    weight_row,
                    packed_activation,
                    blocks_per_row,
                    ctypes.byref(actual),
                )
                if status != 0:
                    raise ValueError("IQ3_XXS scalar row API rejected valid row")
                expected = float(projection[route_index, token_index, output_row])
                error = abs(float(actual.value) - expected)
                if error > ATOL:
                    raise AssertionError(
                        f"row {output_row}: scalar {actual.value} differs from capture "
                        f"{expected} by {error} > {ATOL}"
                    )
                operator_result.append(
                    {
                        "output_row": output_row,
                        "weight_row_sha256": hashlib.sha256(weight_row).hexdigest(),
                        "scalar_output": float(actual.value),
                        "upstream_output": expected,
                        "absolute_error": error,
                    }
                )
        return {
            "task": "P1.246",
            "model_sha256": model_hash,
            "source_revision": SOURCE_REVISION,
            "trace_sha256": TRACE_SHA256,
            "state_slot": int(slot),
            "token_index": token_index,
            "route_index": route_index,
            "expert_id": expert,
            "input_width": INPUT_WIDTH,
            "activation_quantization": "validated Q8_K packer",
            "packed_activation_sha256": activation_payload_sha256,
            "checked_rows": operator_result,
            "maximum_absolute_error": max(
                item["absolute_error"] for item in operator_result
            ),
            "tolerance": ATOL,
            "full_runtime_claim": False,
            "performance_claim": False,
            "gpu_claim": False,
        }
    finally:
        gguf.f.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = validate(args.model, args.trace)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        "PASS actual IQ3_XXS gate/up rows match pinned upstream capture "
        f"(expert {result['expert_id']}, rows {len(result['checked_rows'])}, "
        f"max error {result['maximum_absolute_error']:.3g})"
    )


if __name__ == "__main__":
    main()
