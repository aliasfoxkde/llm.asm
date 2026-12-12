#!/usr/bin/env python3
"""Compute the initial Inkling state from pinned GGUF token embeddings."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import mmap
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from verify_inkling_control_projection_capture import parse as parse_raw

MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
RAW_TRACE_SHA256 = "764f959b72e0fb784019a5c5d9b9ebaf2bd376aba7001158c35d8c3cd42e0548"
TOKEN_FIXTURE_SHA256 = "383c10da306a247c7de2cce6a7bd9626e0ccf8c6943ca8cd2689285550582234"
INVENTORY_SHA256 = "30a32f0c1dba89ec8def19c18de167cfaf08bc16a8a7e18b19460750b74ade39"
NORM_SOURCE_REVISION = "171527522610996f5f0acf12334e185156ca8f44"
WIDTH = 2304
VOCABULARY = 201024
EPSILON = np.float32(9.999999974752427e-7)
SLOTS = ("29", "41")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def pointer(values: np.ndarray):
    return values.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def build_operators(root: Path, directory: Path) -> tuple[ctypes.CDLL, ctypes.CDLL]:
    gather_object = directory / "inkling_bf16_gather.o"
    gather_library = directory / "libinkling_bf16_gather.so"
    norm_library = directory / "libinkling_norm.so"
    subprocess.run(
        [
            "nasm",
            "-f",
            "elf64",
            "-Ishared/",
            "shared/inkling_bf16_gather.asm",
            "-o",
            str(gather_object),
        ],
        cwd=root,
        check=True,
    )
    subprocess.run(
        [
            "cc",
            "-shared",
            "-Wl,-z,noexecstack",
            str(gather_object),
            "-o",
            str(gather_library),
        ],
        check=True,
    )
    subprocess.run(
        [
            "cc",
            "-std=c11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-ffp-contract=off",
            "-fno-tree-vectorize",
            "-march=x86-64",
            "-mno-avx",
            "-mno-avx2",
            "-mno-fma",
            "-mno-f16c",
            "-fPIC",
            "-shared",
            str(root / "shared/inkling_norm.c"),
            "-lm",
            "-o",
            str(norm_library),
        ],
        check=True,
    )
    for library_path in (gather_library, norm_library):
        subprocess.run(
            [
                "python3",
                "scripts/audit_isa.py",
                "--no-avx",
                str(library_path),
            ],
            cwd=root,
            check=True,
        )
    gather = ctypes.CDLL(str(gather_library))
    gather.inkling_bf16_gather_rows.argtypes = [
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_float),
    ]
    gather.inkling_bf16_gather_rows.restype = ctypes.c_int
    norm = ctypes.CDLL(str(norm_library))
    fptr = ctypes.POINTER(ctypes.c_float)
    norm.inkling_rms_norm_apply.argtypes = [
        fptr,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_float,
        fptr,
    ]
    norm.inkling_rms_norm_apply.restype = ctypes.c_int
    norm.inkling_norm_weight_apply.argtypes = [
        fptr,
        fptr,
        ctypes.c_uint64,
        ctypes.c_uint64,
        fptr,
    ]
    norm.inkling_norm_weight_apply.restype = ctypes.c_int
    return gather, norm


def compute_from_verified_model(
    model: Path,
    gather: ctypes.CDLL,
    norm: ctypes.CDLL,
    evidence: Path,
) -> tuple[np.ndarray, list[int]]:
    token_path = evidence / "2026-12-05-p1-124-tokenizer-fixture-validation.json"
    inventory_path = evidence / "2026-12-04-t5500-inkling-iq3s-runtime-tensors.json"
    if sha256(token_path) != TOKEN_FIXTURE_SHA256 or sha256(inventory_path) != INVENTORY_SHA256:
        raise ValueError("pinned token/inventory evidence hash mismatch")
    fixture = json.loads(token_path.read_text())
    inventory = json.loads(inventory_path.read_text())
    tokens = fixture.get("token_ids")
    tensors = {item["name"]: item for item in inventory["tensors"]}
    embedding = tensors.get("token_embd.weight", {})
    norm_weight = tensors.get("token_embd_norm.weight", {})
    if (
        fixture.get("matches_upstream_fixture") is not True
        or not isinstance(tokens, list)
        or len(tokens) != 8
        or any(token < 0 or token >= VOCABULARY for token in tokens)
    ):
        raise ValueError("pinned tokenizer fixture identity differs")
    if (
        embedding.get("type_name") != "BF16"
        or embedding.get("shape") != [WIDTH, VOCABULARY]
        or embedding.get("offset") != 330418304
        or embedding.get("byte_size") != WIDTH * VOCABULARY * 2
        or norm_weight.get("type_name") != "F32"
        or norm_weight.get("shape") != [WIDTH]
        or norm_weight.get("offset") != 1256736896
        or norm_weight.get("byte_size") != WIDTH * 4
        or inventory.get("file_size") != model.stat().st_size
    ):
        raise ValueError("pinned GGUF tensor descriptors or file size differ")

    ids = np.ascontiguousarray(tokens, dtype=np.uint32)
    embeddings = np.empty((len(tokens), WIDTH), dtype=np.float32)
    with model.open("rb") as stream:
        mapped = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_COPY)
        base = ctypes.c_char.from_buffer(mapped)
        source_address = ctypes.addressof(base) + embedding["offset"]
        source = ctypes.cast(source_address, ctypes.POINTER(ctypes.c_uint16))
        gather_function = gather.inkling_bf16_gather_rows
        if not gather_function.argtypes:
            gather_function.argtypes = [
                ctypes.POINTER(ctypes.c_uint16),
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_uint64,
                ctypes.POINTER(ctypes.c_float),
            ]
            gather_function.restype = ctypes.c_int
        status = gather_function(
            source,
            VOCABULARY,
            WIDTH,
            ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            len(tokens),
            pointer(embeddings.reshape(-1)),
        )
        del source
        del base
        mapped.close()
    if status:
        raise ValueError(f"assembly BF16 gather rejected pinned inputs: {status}")

    with model.open("rb") as stream:
        stream.seek(norm_weight["offset"])
        weight_bytes = stream.read(norm_weight["byte_size"])
    if len(weight_bytes) != norm_weight["byte_size"]:
        raise ValueError("truncated token norm weight")
    weights = np.frombuffer(weight_bytes, dtype="<f4").astype(np.float32, copy=True)
    normalized = np.empty_like(embeddings)
    output = np.empty_like(embeddings)
    if norm.inkling_rms_norm_apply(
        pointer(embeddings.reshape(-1)),
        len(tokens),
        WIDTH,
        float(EPSILON),
        pointer(normalized.reshape(-1)),
    ):
        raise ValueError("baseline RMSNorm rejected token embedding rows")
    if norm.inkling_norm_weight_apply(
        pointer(normalized.reshape(-1)),
        pointer(weights),
        embeddings.size,
        WIDTH,
        pointer(output.reshape(-1)),
    ):
        raise ValueError("baseline token norm weighting rejected inputs")
    return output, tokens


def verify(model: Path, evidence: Path, root: Path) -> dict:
    raw_path = evidence / "2026-12-06-p1-293-main-ffn-mix-raw.tsv.gz"
    if sha256(raw_path) != RAW_TRACE_SHA256:
        raise ValueError(f"pinned raw FFN trace hash mismatch: {raw_path}")
    if sha256(model) != MODEL_SHA256:
        raise ValueError("pinned IQ3_S model SHA-256 mismatch")

    raw_meta, visits = parse_raw(raw_path)
    if (
        raw_meta.get("source_revision") != NORM_SOURCE_REVISION
        or raw_meta.get("prompt_token_count") != "8"
        or raw_meta.get("state_slots") != ",".join(SLOTS)
    ):
        raise ValueError("prompt/capture source identity mismatch")

    expected_records = {}
    for slot in SLOTS:
        record = visits[slot]["block_previous_raw_state"]
        if (
            record.get("node_name") != "node_12"
            or record.get("op") != "MUL"
            or record.get("type") != "f32"
            or record.get("shape") != "2304,8,1,1"
        ):
            raise ValueError(f"captured initial block state metadata differs at slot {slot}")
        expected_records[slot] = np.fromiter(
            (float.fromhex(value) for value in record["values_hex"].split(",")),
            dtype=np.float32,
            count=WIDTH * 8,
        )
    if expected_records[SLOTS[0]].tobytes() != expected_records[SLOTS[1]].tobytes():
        raise ValueError("initial block state differs across recurrent visits")

    root = root.resolve()
    with tempfile.TemporaryDirectory(prefix="inkling-token-embedding-") as temp:
        gather, norm = build_operators(root, Path(temp))
        output, tokens = compute_from_verified_model(model, gather, norm, evidence)

    expected = expected_records[SLOTS[0]]
    if output.reshape(-1).tobytes() != expected.tobytes():
        difference = np.abs(output.reshape(-1) - expected)
        raise AssertionError(
            "computed token embedding differs from captured initial state: "
            f"{np.count_nonzero(output.reshape(-1) != expected)} mismatches, "
            f"max_abs={difference.max():.9g}"
        )
    return {
        "task": "P1.311",
        "model_sha256": MODEL_SHA256,
        "model_bytes": model.stat().st_size,
        "raw_trace_sha256": RAW_TRACE_SHA256,
        "token_fixture_sha256": TOKEN_FIXTURE_SHA256,
        "inventory_sha256": INVENTORY_SHA256,
        "source_revision": NORM_SOURCE_REVISION,
        "token_ids": tokens,
        "embedding_rows": len(tokens),
        "embedding_width": WIDTH,
        "bf16_values_gathered_by_sse2_assembly": int(output.size),
        "rms_epsilon": float(EPSILON),
        "norm_and_weight_values": int(output.size),
        "matches_initial_block_state_slots_29_41_bitwise": True,
        "full_runtime_claim": False,
        "gpu_or_performance_claim": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, default=Path("docs/history/evidence"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.model, args.evidence, Path(__file__).resolve().parents[1])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS P1.311 assembly BF16 token gather and computed initial block state")


if __name__ == "__main__":
    main()
