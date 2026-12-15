#!/usr/bin/env python3
"""Verify model-backed callback mapping for the Inkling FFN cross-layer mix."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
SOURCE_REVISION = "171527522610996f5f0acf12334e185156ca8f44"
INDEXES = (11, 29, 41)
BLOCKS = (2, 5, 7)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def parse(path):
    opener = gzip.open if path.suffix == ".gz" else open
    meta = {}
    events = []
    cur = None
    with opener(path, "rt") as f:
        if next(f, "").rstrip() != "format\tinkling-ffn-mix-audit-v1":
            raise ValueError("trace format mismatch")
        for no, line in enumerate(f, 2):
            k, sep, v = line.rstrip("\n").partition("\t")
            if not sep:
                raise ValueError(f"malformed line {no}")
            if k == "visit":
                if cur:
                    events.append(cur)
                cur = {"visit": int(v)}
            elif cur is None:
                meta[k] = v
            else:
                if k in cur:
                    raise ValueError(f"duplicate event field {k}")
                cur[k] = v  # type: ignore[assignment]
    if cur:
        events.append(cur)
    return meta, events


def validate(model, trace):
    if sha(model) != MODEL_SHA256:
        raise ValueError("model hash mismatch")
    meta, events = parse(trace)
    if meta.get("source_revision") != SOURCE_REVISION or meta.get("prompt_token_count") != "8":
        raise ValueError("source/prompt mismatch")
    result = []
    for i, index in enumerate(INDEXES):
        group = [e for e in events if e["visit"] == i]
        norms = [e for e in group if e.get("role") == "norm_candidate"]
        ffn = [e for e in group if e.get("role") == "ffn_inp"]
        if len(norms) != 4 or len(ffn) != 1:
            raise ValueError(f"expected four norm candidates and one ffn_inp at {index}")
        norms.sort(key=lambda e: int(e["occurrence"]))
        if [int(e["occurrence"]) for e in norms] != [1, 2, 3, 4]:
            raise ValueError("norm callback occurrence ordering differs")
        for e in norms:
            if (
                e.get("norm_name") != f"norm-{index}"
                or e.get("norm_op") != "RMS_NORM"
                or e.get("norm_type") != "f32"
                or e.get("norm_shape") != "2304,8,1,1"
            ):
                raise ValueError("norm callback contract differs")
            if e.get("mix_input_type") != "f32" or e.get("mix_input_shape") != "2304,8,1,1":
                raise ValueError("mix input contract differs")
        if [e["norm_input_depends_on_ffn_inp"] for e in norms] != [
            "false",
            "false",
            "false",
            "true",
        ]:
            raise ValueError("could not uniquely associate fourth norm with ffn_inp mix")
        if (
            ffn[0].get("ffn_inp_name") != f"ffn_inp-{index}"
            or ffn[0].get("ffn_inp_op") != "ADD"
            or ffn[0].get("ffn_inp_shape") != "2304,8,1,1"
        ):
            raise ValueError("ffn_inp callback differs")
        if index % 6 != 5:
            raise ValueError("unexpected residual block position")
        result.append(
            {
                "visit_index": i,
                "graph_index": index,
                "state_slot": index,
                "accumulated_block_states": BLOCKS[i],
                "norm_callback_occurrences": 4,
                "ffn_mix_norm_occurrence": 4,
                "unique_dependency_on_ffn_inp": True,
                "raw_mix_callback_exposed": False,
            }
        )
    return {
        "task": "P1.219",
        "model_sha256": MODEL_SHA256,
        "source_revision": SOURCE_REVISION,
        "attention_residual_block_size": 6,
        "reference": "pinned source and same-context callback dependency audit",
        "visits": result,
        "capture_point_identified": "src0 of fourth norm callback, uniquely dependent on ffn_inp",
        "mix_arithmetic_validated": False,
        "full_runtime_claim": False,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--trace", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    r = validate(a.model, a.trace)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(r, indent=2) + "\n")
    print(
        "PASS FFN mix callback mapping; fourth norm uniquely depends on ffn_inp at slots 11/29/41"
    )


if __name__ == "__main__":
    main()
