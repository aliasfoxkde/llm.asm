#!/usr/bin/env python3
"""Verify the post-attention residual and FFN-input callback audit."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
SOURCE_REVISION = "171527522610996f5f0acf12334e185156ca8f44"
INDEXES = (11, 29, 41)
SLOTS = (11, 29, 41)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def parse(path: Path):
    records = []
    current = None
    meta = {}
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        if next(f, "").rstrip() != "format\tinkling-ffn-input-audit-v1":
            raise ValueError("trace format mismatch")
        for n, line in enumerate(f, 2):
            k, sep, v = line.rstrip("\n").partition("\t")
            if not sep:
                raise ValueError(f"bad line {n}")
            if k == "visit":
                if current:
                    records.append(current)
                current = {"visit": int(v)}
            elif current is None:
                meta[k] = v
            else:
                if k in current:
                    raise ValueError(f"duplicate {k} in callback record")
                current[k] = v  # type: ignore[assignment]
    if current:
        records.append(current)
    return meta, records


def validate(model: Path, trace: Path):
    if sha256_file(model) != MODEL_SHA256:
        raise ValueError("model hash mismatch")
    meta, records = parse(trace)
    if (
        meta.get("source_revision") != SOURCE_REVISION
        or meta.get("prompt_token_count") != "8"
        or meta.get("attn_res_block_size") != "6"
    ):
        raise ValueError("source/prompt/residual-block contract mismatch")
    if len(records) != 6:
        raise ValueError(f"expected six callback records, found {len(records)}")
    out = []
    for i, index in enumerate(INDEXES):
        a, ffn = records[2 * i : 2 * i + 2]
        if (a.get("role"), a.get("node"), a.get("op"), a.get("shape")) != (
            "attn_out",
            f"attn_out-{index}",
            "SCALE",
            "2304,8,1,1",
        ):
            raise ValueError(f"attn_out binding mismatch at graph index {index}")
        if (ffn.get("role"), ffn.get("node"), ffn.get("op"), ffn.get("shape")) != (
            "ffn_inp",
            f"ffn_inp-{index}",
            "ADD",
            "2304,8,1,1",
        ):
            raise ValueError(f"ffn_inp binding mismatch at graph index {index}")
        if (
            ffn.get("source0_name"),
            ffn.get("source1_name"),
            ffn.get("attn_out_is_add_source"),
        ) != (f"l_out-{index - 1}", f"attn_out-{index}", "true"):
            raise ValueError(f"residual source mapping mismatch at graph index {index}")
        if index % 6 != 5:
            raise ValueError("unexpected residual branch calculation")
        out.append(
            {
                "visit_index": i,
                "graph_index": index,
                "state_slot": SLOTS[i],
                "attn_out_callback": a["node"],
                "ffn_inp_callback": ffn["node"],
                "residual_op": "ADD",
                "prior_layer_output": ffn["source0_name"],
                "attn_out_is_add_operand": True,
                "ip_mod_residual_block_size": index % 6,
            }
        )
    return {
        "task": "P1.217",
        "model_sha256": MODEL_SHA256,
        "source_revision": SOURCE_REVISION,
        "attention_residual_block_size": 6,
        "visits": out,
        "audit_only": True,
        "residual_arithmetic_validated": False,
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
    print("PASS residual/FFN callback map slots 11/29/41; residual branch is ADD")


if __name__ == "__main__":
    main()
