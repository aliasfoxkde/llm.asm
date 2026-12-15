#!/usr/bin/env python3
"""Extract pinned layer-0 relative projection tensors after full GGUF verification."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from inkling_tensor_views import InklingTensorCatalog, VerifiedTensorPayloads  # noqa: E402

MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"

TENSORS = {
    "blk.0.attn_rel.weight": ("relative_weight.bin", 30, (2304, 384), 1_769_472),
    "blk.0.attn_rel_clip.weight": ("relative_clip.bin", 0, (16, 24), 1_536),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()

    def read(name):
        return json.loads((args.evidence_dir / name).read_text())

    catalog = InklingTensorCatalog.from_evidence(
        read("2026-12-04-inkling-model-manifest.json"),
        read("2026-12-04-t5500-inkling-iq3s-runtime-tensors.json"),
        read("2026-12-05-p1-132-inkling-sidecar-v1.json"),
        read("2026-12-05-p1-122-inkling-tensor-role-map.json"),
    )
    result = {"task": "P1.342", "model_sha256": MODEL_SHA256, "tensors": {}}
    with VerifiedTensorPayloads(catalog, args.model) as reader:
        if reader.source_sha256 != MODEL_SHA256:
            raise ValueError("model SHA256 differs from the pinned IQ3_S artifact")
        args.out_dir.mkdir(parents=True, exist_ok=True)
        for name, (filename, type_id, shape, byte_size) in TENSORS.items():
            view = catalog.get(name)
            if (view.ggml_type_id, view.shape, view.byte_size) != (type_id, shape, byte_size):
                raise ValueError(f"pinned tensor descriptor differs: {name}")
            payload = reader.read_range(name, 0, byte_size)
            path = args.out_dir / filename
            path.write_bytes(payload)
            result["tensors"][name] = {  # type: ignore[index]
                "file": filename,
                "type_id": type_id,
                "shape": list(shape),
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS extracted and hashed pinned BF16 relative weight and F32 clip scales")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
