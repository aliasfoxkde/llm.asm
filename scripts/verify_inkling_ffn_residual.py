#!/usr/bin/env python3
"""Check model-backed Inkling ffn_inp residual additions against F64 references."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
SOURCE_REVISION = "171527522610996f5f0acf12334e185156ca8f44"
INDEXES = (11, 29, 41)
SLOTS = (11, 29, 41)


def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def parse(path):
    opener = gzip.open if path.suffix == ".gz" else open
    metadata = {}
    visits = {}  # type: ignore[var-annotated]
    current = None
    stage = None
    with opener(path, "rt") as f:
        if next(f, "").rstrip() != "format\tinkling-ffn-residual-capture-v1":
            raise ValueError("trace format mismatch")
        for line_no, line in enumerate(f, 2):
            key, sep, value = line.rstrip("\n").partition("\t")
            if not sep:
                raise ValueError(f"malformed line {line_no}")
            if key == "visit":
                idx = int(value)
                current = visits.setdefault(idx, {"visit": idx, "roles": {}})
                stage = None
            elif key == "slot" and current is not None and stage is None:
                current["slot"] = value
            elif key == "role":
                stage = value
                current["roles"][stage] = {}  # type: ignore[index]
            elif current is None:
                metadata[key] = value
            elif stage is None:
                raise ValueError(f"field {key} before role")
            elif key == "values_hex":
                vals = np.fromiter((float.fromhex(x) for x in value.split(",")), dtype=np.float32)
                shape = tuple(int(x) for x in current["roles"][stage]["shape"].split(","))
                if math.prod(shape) != vals.size:
                    raise ValueError(f"value count mismatch at line {line_no}")
                current["roles"][stage]["values"] = vals
            else:
                current["roles"][stage][key] = value
    return metadata, [visits[i] for i in sorted(visits)]


def validate(model, trace):
    if sha256_file(model) != MODEL_SHA256:
        raise ValueError("model hash mismatch")
    metadata, visits = parse(trace)
    if (
        metadata.get("source_revision") != SOURCE_REVISION
        or metadata.get("prompt_token_count") != "8"
        or metadata.get("attn_res_block_size") != "6"
    ):
        raise ValueError("pinned source/prompt/residual block differs")
    if len(visits) != 3:
        raise ValueError("expected three captured visits")
    results = []
    for i, index in enumerate(INDEXES):
        visit = visits[i]
        roles = visit["roles"]
        slot = SLOTS[i]
        if (
            visit["visit"] != i
            or visit.get("slot") != str(slot)
            or set(roles) != {"prior_l_out", "attn_out", "ffn_inp"}
        ):
            raise ValueError(f"visit mapping or role set differs at slot {slot}")
        prior, attn, out = (roles[x] for x in ("prior_l_out", "attn_out", "ffn_inp"))
        for role, expected_node in (
            (prior, f"l_out-{index - 1}"),
            (attn, f"attn_out-{index}"),
            (out, f"ffn_inp-{index}"),
        ):
            if (
                role.get("node") != expected_node
                or role.get("shape") != "2304,8,1,1"
                or role.get("type", "f32") != "f32"
            ):
                raise ValueError(f"tensor callback contract differs at slot {slot}")
            if role["values"].size != 18432:
                raise ValueError(f"element count differs at slot {slot}")
        if (
            out.get("op") != "ADD"
            or out.get("source0_name") != prior["node"]
            or out.get("source1_name") != attn["node"]
            or out.get("attn_out_is_add_source") != "true"
        ):
            raise ValueError(f"residual operand mapping differs at slot {slot}")
        a = prior["values"].reshape(8, 2304).astype(np.float64)
        b = attn["values"].reshape(8, 2304).astype(np.float64)
        expected = (a + b).astype(np.float32)
        actual = out["values"].reshape(8, 2304)
        error = np.abs(actual - expected)
        max_error = float(np.max(error))
        if actual.tobytes() != expected.tobytes():
            raise AssertionError(f"F32 residual addition mismatch at slot {slot}: {max_error}")
        results.append(
            {
                "visit_index": i,
                "state_slot": slot,
                "elements": int(actual.size),
                "bitwise_equal_to_independent_f64_sum_rounded_to_f32": True,
                "maximum_absolute_error": max_error,
            }
        )
    return {
        "task": "P1.218",
        "model_sha256": MODEL_SHA256,
        "source_revision": SOURCE_REVISION,
        "reference": "F64 addition of captured F32 operands, rounded to F32",
        "visits": results,
        "all_three_residuals_validated": True,
        "full_runtime_claim": False,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--trace", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    result = validate(a.model, a.trace)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS F32 residual additions slots 11/29/41; exact bitwise parity")


if __name__ == "__main__":
    main()
