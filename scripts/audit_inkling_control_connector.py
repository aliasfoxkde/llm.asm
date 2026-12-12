#!/usr/bin/env python3
"""Audit the remaining model-backed FFN loop-controller connector seam."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from verify_inkling_ffn_multivisit_mix import REVISION, parse

TRACE_SHA256 = "790953c29a9f68d559b549919f3e74517f0d24ddf96f89ccbb6e6c88776b7635"
MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
REQUIRED_TENSORS = {
    "blk.11.loop_ffn_ctrl_down.weight": (0, 2, (4608, 64), 1_179_648),
    "blk.11.loop_ffn_ctrl_gain.weight": (0, 2, (64, 2304), 589_824),
    "blk.11.loop_ffn_ctrl_forget.weight": (0, 2, (64, 2304), 589_824),
}


def audit(catalog_map: Path, control_trace: Path) -> dict:
    root = Path(__file__).resolve().parents[1]
    if hashlib.sha256(control_trace.read_bytes()).hexdigest() != TRACE_SHA256:
        raise ValueError("P1.263 controller trace hash mismatch")
    tensors_doc = json.loads(catalog_map.read_text())
    if (
        tensors_doc.get("catalog_tensor_count") != 704
        or tensors_doc.get("catalog_runtime_executable") is not False
    ):
        raise ValueError("catalog inventory identity or scope mismatch")
    tensors = {row["name"]: row for row in tensors_doc["tensors"]}
    descriptors = []
    for name, (type_id, rank, shape, byte_size) in REQUIRED_TENSORS.items():
        row = tensors.get(name)
        if row is None:
            raise ValueError(f"missing catalog tensor {name}")
        if (row["ggml_type_id"], row["rank"], tuple(row["gguf_shape"]), row["byte_size"]) != (
            type_id,
            rank,
            shape,
            byte_size,
        ):
            raise ValueError(f"catalog descriptor mismatch for {name}")
        descriptors.append(
            {
                "name": name,
                "type": row["ggml_type_name"],
                "shape": list(shape),
                "byte_size": byte_size,
                "offset": row["offset"],
            }
        )

    metadata, visits = parse(control_trace, "inkling-ffn-control-capture-v2")
    if (
        metadata.get("source_revision") != REVISION
        or metadata.get("prompt_token_count") != "8"
        or metadata.get("state_slots") != "29,41"
        or set(visits) != {"29", "41"}
    ):
        raise ValueError("controller trace source or visit metadata mismatch")
    captures = []
    for slot in ("29", "41"):
        visit = visits[slot]
        captured_roles = {}
        for role in ("mixed_cur", "forget_gate", "gain_gate", "message"):
            values = visit[role]["values"]
            if values.size != 18_432:
                raise ValueError(f"unexpected {role} width at slot {slot}")
            captured_roles[role] = int(values.size)
        captures.append({"state_slot": int(slot), "captured_operator_values": captured_roles})

    headers = list((root / "shared").glob("*.h"))
    exported_apis = []
    for header in headers:
        for line in header.read_text().splitlines():
            if line.lstrip().startswith("int inkling_"):
                exported_apis.append(line.strip())
    f32_matvec_apis = [
        line for line in exported_apis if "matvec" in line.lower() and "f32" in line.lower()
    ]
    if f32_matvec_apis:
        raise ValueError("an Inkling F32 matvec API exists; audit selection must be revisited")

    return {
        "task": "P1.280",
        "model_sha256": MODEL_SHA256,
        "capture_sha256": TRACE_SHA256,
        "source_revision": REVISION,
        "controller_weight_descriptors": descriptors,
        "captured_controller_operands": captures,
        "checked_inkling_f32_matvec_api_found": False,
        "missing_intermediates": [
            "RMS-normalized concat(cur,message) controller matmul input (4608 values per token)",
            "loop_ffn_ctrl_down output (64 values per token)",
        ],
        "next_prerequisite": "capture and validate those two controller projection intermediates, then implement/bind the smallest F32 matvec slice",
        "full_runtime_claim": False,
        "gpu_claim": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog-map", type=Path, required=True)
    parser.add_argument("--control-trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.catalog_map, args.control_trace)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS catalog controller-weight descriptors and capture-fed operator inputs audited")


if __name__ == "__main__":
    main()
