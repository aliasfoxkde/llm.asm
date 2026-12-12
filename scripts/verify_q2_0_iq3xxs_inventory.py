#!/usr/bin/env python3
"""Compare pinned IQ3_XXS Q2_0 tensor ranges through Python and C decoders."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import io
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import requests

from gguf_q2_to_asmbin import GGML_Q2_0, GGUF

ROOT = Path(__file__).resolve().parents[1]
REVISION = "f0da1097633dd7c2f5733e4077cff861be122245"
ARTIFACTS = {
    "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf": {
        "size": 11425259648,
        "sha256": "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb",
        "count": 3,
    },
    "Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf": {
        "size": 10608205952,
        "sha256": "f6533d05a0f01d6187160a51dc43e136b39dcc69485c2b819fda7ade0f4611ea",
        "count": 6,
    },
}
FILE = "Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf"
URL = f"https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/resolve/{REVISION}/"
CHUNK_BYTES = 3 * 1024 * 1024


def verify(inventory: dict, url: str | None = None, session=None) -> dict:
    file = inventory.get("file")
    if file not in ARTIFACTS:
        raise ValueError("inventory does not identify a pinned IQ3_S/IQ3_XXS artifact")
    pinned = ARTIFACTS[file]
    size = pinned["size"]
    sha256 = pinned["sha256"]
    if inventory.get("file_size") != size:
        raise ValueError("inventory artifact size does not match the pinned manifest")
    recorded_sha = inventory.get("artifact_sha256_pinned_not_recomputed", inventory.get("sha256"))
    if recorded_sha is not None and recorded_sha != sha256:
        raise ValueError("inventory artifact hash does not match the pinned manifest")
    if inventory.get("revision", REVISION) != REVISION:
        raise ValueError("inventory revision does not match the pinned manifest")
    url = url or URL + file
    tensors = [t for t in inventory["tensors"] if t.get("type_id") == 42]
    if len(tensors) != pinned["count"]:
        raise ValueError(f"expected {pinned['count']} Q2_0 tensors, found {len(tensors)}")
    own_session = session is None
    session = session or requests.Session()
    results = []
    with tempfile.TemporaryDirectory(prefix="q2-0-iq3xxs-oracle-") as temp:
        library = Path(temp) / "libq2_oracle.so"
        subprocess.run(
            [
                "gcc",
                "-O2",
                "-std=c11",
                "-shared",
                "-fPIC",
                str(ROOT / "scripts/reference/q2_0_upstream_oracle.c"),
                "-o",
                str(library),
            ],
            check=True,
        )
        oracle = ctypes.CDLL(str(library)).ggml_q2_0_dequantize_fixture
        oracle.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
        ]
        oracle.restype = ctypes.c_int
        for index, tensor in enumerate(sorted(tensors, key=lambda t: t["name"]), 1):
            shape = tuple(int(x) for x in tensor["shape"])
            elements = int(np.prod(shape))
            if elements % 64:
                raise ValueError(f"{tensor['name']}: shape is not QK2_0=64 aligned")
            blocks = elements // 64
            expected_bytes = blocks * 18
            if tensor["byte_size"] != expected_bytes:
                raise ValueError(
                    f"{tensor['name']}: pinned byte size does not match 64-element Q2_0 blocks"
                )
            payload_hash = hashlib.sha256()
            decoded_hash = hashlib.sha256()
            for first in range(0, blocks, CHUNK_BYTES // 18):
                count = min(CHUNK_BYTES // 18, blocks - first)
                length = count * 18
                start = tensor["offset"] + first * 18
                end = start + length - 1
                response = session.get(
                    url,
                    headers={
                        "Range": f"bytes={start}-{end}",
                        "User-Agent": "llm.asm-readonly-validation",
                    },
                    timeout=(30, 180),
                    stream=True,
                )
                with response:
                    if (
                        response.status_code != 206
                        or response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}"
                    ):
                        raise ValueError(
                            f"unexpected range response for {tensor['name']} block {first}"
                        )
                    raw = response.raw.read(length + 1)
                if len(raw) != length:
                    raise ValueError(
                        f"truncated/oversized payload for {tensor['name']} block {first}"
                    )
                payload_hash.update(raw)
                reader = GGUF.__new__(GGUF)
                reader.f = io.BytesIO(raw)
                reader.tensors = {
                    tensor["name"]: {
                        "shape": (count * 64,),
                        "type": GGML_Q2_0,
                        "start": 0,
                        "nbytes": length,
                        "q2_group": 64,
                    }
                }
                py = reader.read_f32(tensor["name"]).reshape(-1)
                source = (ctypes.c_uint8 * length).from_buffer_copy(raw)
                output = (ctypes.c_float * (count * 64))()
                if oracle(source, count, 64, output) != 0:
                    raise ValueError(f"C oracle rejected {tensor['name']} block {first}")
                c_values = np.ctypeslib.as_array(output)
                if not np.array_equal(py.view(np.uint32), c_values.view(np.uint32)):
                    raise ValueError(f"Python/C mismatch in {tensor['name']} block {first}")
                decoded_hash.update(py.tobytes())
            results.append(
                {
                    "name": tensor["name"],
                    "shape": list(shape),
                    "offset": tensor["offset"],
                    "payload_bytes": expected_bytes,
                    "blocks": blocks,
                    "payload_sha256": payload_hash.hexdigest(),
                    "decoded_f32_sha256": decoded_hash.hexdigest(),
                    "python_c_bitwise_equal": True,
                }
            )
            print(
                f"{index}/{len(tensors)} {tensor['name']} PASS ({expected_bytes} bytes)", flush=True
            )
    if own_session:
        session.close()
    return {
        "artifact": file,
        "revision": REVISION,
        "file_size": size,
        "artifact_sha256_pinned_not_recomputed": sha256,
        "architecture": inventory["architecture"],
        "group_size": 64,
        "group_size_source": "pinned ggml-common.h QK2_0=64",
        "total_payload_bytes": sum(t["payload_bytes"] for t in results),
        "tensor_count": len(results),
        "all_python_c_bitwise_equal": True,
        "oracle": "formula transcription of pinned ggml dequantize_row_q2_0",
        "retrieval": "sequential immutable-revision HTTP ranges; payload not persisted",
        "tensors": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("--url", default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(json.loads(args.inventory.read_text()), args.url)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"PASS: {result['tensor_count']} Q2_0 tensors / {result['total_payload_bytes']} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
