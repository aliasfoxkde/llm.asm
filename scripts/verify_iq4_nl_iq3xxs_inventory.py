#!/usr/bin/env python3
"""Stream IQ3_XXS-variant IQ4_NL ranges through Python and a compiled C oracle."""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import requests
from gguf_iq4_nl import BLOCK_BYTES, decode_iq4_nl

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ORACLE = ROOT / "scripts/reference/iq4_nl_upstream_oracle.c"
CHUNK_BLOCKS = (4 * 1024 * 1024) // BLOCK_BYTES
ARTIFACT_URL = (
    "https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/resolve/"
    "f0da1097633dd7c2f5733e4077cff861be122245/Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf"
)
ARTIFACT_FILE = "Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf"
ARTIFACT_REVISION = "f0da1097633dd7c2f5733e4077cff861be122245"
ARTIFACT_SIZE = 10608205952
ARTIFACT_SHA256 = "f6533d05a0f01d6187160a51dc43e136b39dcc69485c2b819fda7ade0f4611ea"


def _read_exact(stream, count: int) -> bytes:
    chunks = []
    remaining = count
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            raise ValueError(f"truncated ranged tensor payload: missing {remaining} bytes")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def verify_stream(tensor: dict, stream, oracle) -> dict:
    if tensor.get("type_id") != 20 or tensor.get("type_name") != "IQ4_NL":
        raise ValueError("tensor must be GGML IQ4_NL type ID 20")
    shape = tuple(int(dim) for dim in tensor["shape"])
    elements = math.prod(shape)
    if elements % 32:
        raise ValueError("IQ4_NL element count must be divisible by 32")
    nblocks = elements // 32
    expected_bytes = nblocks * BLOCK_BYTES
    if tensor.get("byte_size") != expected_bytes:
        raise ValueError("inventory byte size disagrees with IQ4_NL block layout")
    payload_hash = hashlib.sha256()
    decoded_hash = hashlib.sha256()
    for start in range(0, nblocks, CHUNK_BLOCKS):
        count = min(CHUNK_BLOCKS, nblocks - start)
        raw = _read_exact(stream, count * BLOCK_BYTES)
        payload_hash.update(raw)
        python_values = decode_iq4_nl(raw, (count * 32,))
        data = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
        output = (ctypes.c_float * (count * 32))()
        if oracle(data, count, output) != 0:
            raise ValueError(f"C oracle rejected {tensor['name']} block {start}")
        c_values = np.ctypeslib.as_array(output)
        if not np.array_equal(python_values.view(np.uint32), c_values.view(np.uint32)):
            raise ValueError(f"Python/C mismatch: {tensor['name']} block {start}")
        decoded_hash.update(python_values.tobytes())
    if stream.read(1):
        raise ValueError(f"ranged response exceeds expected payload size for {tensor['name']}")
    return {
        "name": tensor["name"],
        "shape": list(shape),
        "type_id": 20,
        "offset": tensor["offset"],
        "payload_bytes": expected_bytes,
        "blocks": nblocks,
        "payload_sha256": payload_hash.hexdigest(),
        "decoded_f32_sha256": decoded_hash.hexdigest(),
        "python_c_bitwise_equal": True,
        "chunk_blocks": CHUNK_BLOCKS,
    }


def _compile_oracle(source: Path, directory: Path):
    library = directory / "libiq4_nl_oracle.so"
    subprocess.run(
        ["gcc", "-O2", "-std=gnu11", "-shared", "-fPIC", str(source), "-o", str(library)],
        check=True,
    )
    oracle = ctypes.CDLL(str(library)).ggml_iq4_nl_dequantize_fixture
    oracle.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_float),
    ]
    oracle.restype = ctypes.c_int
    return oracle


def verify_inventory(
    inventory: dict,
    artifact_url: str = ARTIFACT_URL,
    oracle_source: Path = DEFAULT_ORACLE,
    opener=None,
    progress=print,
    exclude_names=(),
    partial_path=None,
) -> dict:
    if inventory.get("file") != ARTIFACT_FILE or inventory.get("revision") != ARTIFACT_REVISION:
        raise ValueError("inventory does not match pinned IQ3_XXS artifact revision")
    if (
        inventory.get("file_size") != ARTIFACT_SIZE
        or inventory.get("artifact_sha256_pinned_not_recomputed") != ARTIFACT_SHA256
    ):
        raise ValueError("inventory does not match pinned IQ3_XXS artifact identity")
    all_tensors = sorted(
        (t for t in inventory["tensors"] if t.get("type_id") == 20), key=lambda t: t["name"]
    )
    if len(all_tensors) != 18:
        raise ValueError(f"pinned IQ3_XXS IQ4_NL tensor count changed: {len(all_tensors)}")
    excluded = set(exclude_names)
    if not excluded.issubset({t["name"] for t in all_tensors}):
        raise ValueError("exclusion includes a non-IQ4_NL tensor")
    tensors = [t for t in all_tensors if t["name"] not in excluded]
    if not tensors:
        raise ValueError("no IQ4_NL tensors selected")
    records = []
    total = 0
    completed = {}
    if partial_path and Path(partial_path).exists():
        partial = json.loads(Path(partial_path).read_text())
        if (
            partial.get("artifact") != ARTIFACT_FILE
            or partial.get("artifact_revision") != ARTIFACT_REVISION
        ):
            raise ValueError("partial evidence artifact identity mismatch")
        completed = {x["name"]: x for x in partial.get("tensors", [])}
    session = requests.Session() if opener is None else None
    with tempfile.TemporaryDirectory(prefix="iq4-nl-inventory-oracle-") as temp:
        oracle = _compile_oracle(oracle_source, Path(temp))
        for index, tensor in enumerate(tensors, 1):
            start = tensor["offset"]
            length = tensor["byte_size"]
            if start != inventory["data_offset"] + tensor["data_offset_relative"]:
                raise ValueError(f"absolute/relative offset mismatch: {tensor['name']}")
            if tensor["name"] in completed:
                record = completed[tensor["name"]]
                if not record.get("python_c_bitwise_equal"):
                    raise ValueError(f"invalid partial result for {tensor['name']}")
                records.append(record)
                total += length
                progress(f"{index}/{len(tensors)} {tensor['name']} RESUME")
                continue
            end = start + length - 1
            headers = {"Range": f"bytes={start}-{end}", "User-Agent": "llm.asm-readonly-validation"}
            response = None
            for attempt in range(4):
                try:
                    if opener is None:
                        response = session.get(  # type: ignore[union-attr]
                            artifact_url, headers=headers, timeout=(30, 180), stream=True
                        )
                    else:
                        response = opener(
                            urllib.request.Request(artifact_url, headers=headers), timeout=180
                        )
                    status = getattr(response, "status", getattr(response, "status_code", None))
                    if status in (429, 500, 502, 503, 504) and attempt < 3:
                        response.close()
                        time.sleep(2**attempt)
                        continue
                    break
                except (requests.exceptions.RequestException, urllib.error.URLError) as exc:
                    if attempt == 3:
                        raise
                    progress(f"{index}/{len(tensors)} {tensor['name']} retry: {type(exc).__name__}")
                    time.sleep(2**attempt)
            with response:  # type: ignore[union-attr]
                status = getattr(response, "status", getattr(response, "status_code", None))
                if status != 206:
                    raise ValueError(f"expected HTTP 206 for {tensor['name']}; received {status}")
                expected_range = f"bytes {start}-{end}/{inventory['file_size']}"
                if response.headers.get("Content-Range") != expected_range:  # type: ignore[union-attr]
                    raise ValueError(f"unexpected Content-Range for {tensor['name']}")
                result = verify_stream(
                    tensor,
                    response.raw if hasattr(response, "raw") else response,  # type: ignore[union-attr]
                    oracle,
                )
            records.append(result)
            total += length
            progress(f"{index}/{len(tensors)} {tensor['name']} PASS ({length} bytes)")
            if partial_path:
                Path(partial_path).write_text(
                    json.dumps(
                        {
                            "artifact": ARTIFACT_FILE,
                            "artifact_revision": ARTIFACT_REVISION,
                            "tensors": records,
                        },
                        indent=2,
                    )
                    + "\n"
                )
    if session:
        session.close()
    return {
        "artifact": inventory["file"],
        "artifact_revision": ARTIFACT_REVISION,
        "artifact_file_size": inventory["file_size"],
        "artifact_sha256_pinned_not_recomputed": ARTIFACT_SHA256,
        "iq4_nl_tensor_count": len(records),
        "excluded_tensor_names": sorted(excluded),
        "total_payload_bytes": total,
        "all_python_c_bitwise_equal": True,
        "retrieval": "sequential immutable-revision HTTP range requests",
        "chunk_blocks": CHUNK_BLOCKS,
        "tensors": records,
    }


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("--url", default=ARTIFACT_URL)
    parser.add_argument("--exclude", action="append", default=[])
    parser.add_argument("--oracle", type=Path, default=DEFAULT_ORACLE)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    partial = args.out.with_suffix(args.out.suffix + ".partial.json")
    result = verify_inventory(
        json.loads(args.inventory.read_text()),
        args.url,
        args.oracle,
        exclude_names=args.exclude,
        partial_path=partial,
    )
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    partial.unlink(missing_ok=True)
    print(
        f"PASS: {result['iq4_nl_tensor_count']} IQ4_NL tensors / {result['total_payload_bytes']} bytes; all blocks match"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
