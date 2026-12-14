#!/usr/bin/env python3
"""Reconcile per-artifact GGML type counts with reader and actual-parity evidence."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "docs/history/evidence"
FORMATS = {
    0: ("F32", "float reader"),
    8: ("Q8_0", "Q8 decoder/repacker"),
    12: ("Q4_K", "standalone decoder + reader"),
    13: ("Q5_K", "standalone decoder + reader"),
    14: ("Q6_K", "standalone decoder + reader"),
    16: ("IQ2_XXS", "standalone decoder + reader"),
    17: ("IQ2_XS", "standalone decoder + reader"),
    18: ("IQ3_XXS", "standalone decoder + reader"),
    19: ("IQ1_S", "standalone decoder + reader"),
    20: ("IQ4_NL", "standalone decoder + reader"),
    21: ("IQ3_S", "standalone decoder + reader"),
    22: ("IQ2_S", "standalone decoder + reader"),
    23: ("IQ4_XS", "standalone decoder + reader"),
    30: ("BF16", "BF16-to-F32 reader"),
    42: ("Q2_0", "source-pinned 64-element decoder; Qwen3 converter architecture gate"),
}
READER_ACTUAL = {
    "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf": {
        0: (478, "P1.104"),
        8: (11, "P1.34"),
        12: (22, "P1.47"),
        13: (29, "P1.51"),
        14: (49, "P1.57"),
        16: (6, "P1.102"),
        17: (2, "P1.94"),
        18: (6, "P1.100"),
        19: (3, "P1.96"),
        20: (21, "P1.43"),
        22: (3, "P1.98"),
        21: (4, "P1.65"),
        23: (10, "P1.92"),
        30: (57, "P1.103"),
        42: (3, "P1.121"),
    },
    "Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf": {
        0: (478, "P1.113"),
        8: (5, "P1.106"),
        12: (21, "P1.114"),
        13: (29, "P1.115"),
        14: (29, "P1.116"),
        16: (6, "P1.73"),
        17: (6, "P1.77"),
        18: (2, "P1.69"),
        19: (3, "P1.81"),
        20: (18, "P1.117"),
        21: (1, "P1.118"),
        22: (6, "P1.85"),
        23: (37, "P1.89"),
        30: (57, "P1.112"),
        42: (6, "P1.120"),
    },
}
ACTUAL = {
    "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf": {
        0: (478, "P1.104"),
        8: (11, "P1.34"),
        12: (22, "P1.46"),
        13: (29, "P1.50"),
        14: (49, "P1.54"),
        16: (6, "P1.101"),
        17: (2, "P1.93"),
        18: (6, "P1.99"),
        19: (3, "P1.95"),
        20: (21, "P1.42"),
        22: (3, "P1.97"),
        21: (4, "P1.63"),
        23: (10, "P1.91"),
        30: (57, "P1.103"),
        42: (3, "P1.121"),
    },
    "Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf": {
        0: (478, "P1.113"),
        8: (5, "P1.106"),
        12: (21, "P1.107"),
        13: (29, "P1.108"),
        14: (29, "P1.109"),
        16: (6, "P1.71"),
        17: (6, "P1.75"),
        18: (2, "P1.67"),
        19: (3, "P1.79"),
        20: (18, "P1.110"),
        21: (1, "P1.111/P1.118"),
        22: (6, "P1.83"),
        23: (37, "P1.87"),
        30: (57, "P1.112"),
        42: (6, "P1.120"),
    },
}


def audit(
    iq3s_path=BASE / "2026-12-04-t5500-inkling-iq3s-runtime-tensors.json",
    iq3xxs_path=BASE / "2026-12-04-p1-105-iq3-xxs-full-inventory.json",
):
    a = json.loads(Path(iq3s_path).read_text())
    b = json.loads(Path(iq3xxs_path).read_text())
    counts_a = Counter(int(t["type_id"]) for t in a["tensors"])
    counts_b = {int(k): int(v) for k, v in b["ggml_type_counts"].items()}
    if len(a["tensors"]) != 704 or sum(counts_b.values()) != 704:
        raise ValueError("both pinned variants must have 704 tensor records")
    if (
        b.get("architecture") != "inkling2_loop"
        or b.get("metadata", {}).get("general.architecture") != "inkling2_loop"
    ):
        raise ValueError("IQ3_XXS exact-header inventory must prove inkling2_loop architecture")
    if set(counts_a) != set(FORMATS) or set(counts_b) != set(FORMATS):
        raise ValueError(
            "pinned artifact type set changed; update the format map only after source review"
        )
    artifacts = []
    for name, revision, counts in (
        (a["file"], "manifest revision f0da1097633dd7c2f5733e4077cff861be122245", counts_a),
        (b["file"], b["revision"], counts_b),
    ):
        actual = ACTUAL[name]
        reader_actual = READER_ACTUAL[name]
        rows = []
        for tid in sorted(counts):
            fmt, reader = FORMATS[tid]
            verified = actual.get(tid)
            n, task = verified if verified else (0, None)
            reader_n, reader_task = reader_actual.get(tid, (0, None))
            if n > counts[tid] or reader_n > counts[tid]:
                raise ValueError(f"{name} type {tid}: validated count exceeds inventory")
            rows.append(
                {
                    "type_id": tid,
                    "format": fmt,
                    "inventory_tensors": counts[tid],
                    "decoder_reader_status": reader,
                    "actual_parity_tensors": n,
                    "actual_parity_task": task,
                    "complete_actual_parity": n == counts[tid],
                    "reader_actual_parity_tensors": reader_n,
                    "reader_actual_parity_task": reader_task,
                    "complete_reader_actual_parity": reader_n == counts[tid],
                }
            )
        artifacts.append(
            {
                "file": name,
                "revision": revision,
                "file_size": a["file_size"] if name == a["file"] else b["file_size"],
                "tensor_count": sum(counts.values()),
                "type_counts": {str(k): counts[k] for k in sorted(counts)},
                "types": rows,
                "all_actual_tensor_parity_complete": all(r["complete_actual_parity"] for r in rows),
                "all_reader_actual_parity_complete": all(
                    r["complete_reader_actual_parity"] for r in rows
                ),
            }
        )
    return {
        "method": "Compare exact metadata record counts; actual parity references are checked-in phase reports. Whole-file hashes remain pinned, not recomputed.",
        "formats_with_decoder_or_reader_code": len(FORMATS),
        "artifacts": artifacts,
        "architecture_gate": {
            "iq3_s": "inkling2_loop (P0.13a metadata/C API cross-check)",
            "iq3_xxs": b["architecture"],
            "converter_guard": "scripts/gguf_q2_to_asmbin.py asserts general.architecture == qwen3 before Qwen3-specific metadata and tensor mapping",
            "q2_0_inventory_tensors": {
                "iq3_s": counts_a.get(42, 0),
                "iq3_xxs": counts_b.get(42, 0),
            },
            "unblock_requirement": "Implement and test an Inkling2Loop-specific converter/model mapping with source-pinned metadata and tensor-shape coverage; do not remove the Qwen3 guard or route Inkling tensors through Qwen3 assumptions.",
        },
        "remaining_gates": [
            "No full Inkling2Loop model converter or runtime; architecture mapping, recurrent execution, tokenizer/template and adapter application remain absent.",
            "Q2_0 payload reader parity is complete for both pinned artifacts; the architecture-specific converter and runtime remain unimplemented.",
            "P0.7 V100 physical integration and P0.10 idle RTX runtime remain.",
        ],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    result = audit()
    a.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        "PASS:",
        len(result["artifacts"]),
        "artifact variants;",
        result["formats_with_decoder_or_reader_code"],
        "types mapped",
    )


if __name__ == "__main__":
    main()
