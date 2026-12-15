#!/usr/bin/env python3
"""Validate later-pass Inkling state-mix arithmetic and its control input bridge."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
REVISION = "171527522610996f5f0acf12334e185156ca8f44"
SLOTS = ("29", "41")
MIX_ROLES = {
    "normalized_state_stack",
    "query",
    "score_node_buffer_after_softmax",
    "probabilities",
    "mix_output",
}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def parse(path: Path, expected_format: str) -> tuple[dict[str, str], dict[str, dict[str, dict]]]:
    opener = gzip.open if path.suffix == ".gz" else open
    metadata: dict[str, str] = {}
    visits: dict[str, dict[str, dict]] = {}
    slot = role = None
    with opener(path, "rt") as stream:
        if next(stream, "").rstrip("\n") != f"format\t{expected_format}":
            raise ValueError(f"trace format mismatch: {path}")
        for line_no, line in enumerate(stream, 2):
            line = line.rstrip("\n")
            if line == "visit_end":
                slot = role = None
                continue
            key, sep, value = line.partition("\t")
            if not sep:
                raise ValueError(f"malformed trace line {line_no}")
            if key == "visit":
                slot = value
                if slot in visits:
                    raise ValueError(f"duplicate visit {slot}")
                visits[slot] = {}
            elif key == "role":
                if slot is None or value in visits[slot]:
                    raise ValueError(f"misplaced or duplicate role at line {line_no}")
                role = value
                visits[slot][role] = {"meta": {}, "values": None}
            elif key == "values_hex":
                if role is None:
                    raise ValueError(f"orphan values at line {line_no}")
                visits[slot][role]["values"] = np.fromiter(  # type: ignore[index]
                    (float.fromhex(x) for x in value.split(",")), dtype=np.float32
                )
            elif slot is None:
                metadata[key] = value
            elif role is None:
                visits[slot].setdefault("_meta", {})[key] = value
            else:
                visits[slot][role]["meta"][key] = value
    return metadata, visits


def record(visit: dict[str, dict], role: str) -> dict:
    item = visit[role]
    if item["values"] is None or item["meta"].get("type") != "f32":
        raise ValueError(f"missing/non-F32 role {role}")
    shape = tuple(map(int, item["meta"].get("shape", "").split(",")))
    if len(shape) != 4 or math.prod(shape) != item["values"].size:
        raise ValueError(f"invalid shape/count for {role}")
    item["shape"] = shape
    return item


def validate(model: Path, trace: Path, control_trace: Path) -> dict:
    if digest(model) != MODEL_SHA256:
        raise ValueError("model hash mismatch")
    metadata, visits = parse(trace, "inkling-ffn-control-capture-v2")
    control_meta, control_visits = parse(control_trace, "inkling-ffn-control-capture-v1")
    for meta in (metadata, control_meta):
        if meta.get("source_revision") != REVISION or meta.get("prompt_token_count") != "8":
            raise ValueError("source/prompt mismatch")
    if (
        metadata.get("state_slots") != ",".join(SLOTS)
        or set(visits) != set(SLOTS)
        or set(control_visits) != set(SLOTS)
    ):
        raise ValueError("visit mapping mismatch")
    summaries = []
    for slot in SLOTS:
        visit = visits[slot]
        if set(visit) - {"_meta"} != MIX_ROLES | {
            "mixed_cur",
            "forget_gate",
            "gain_gate",
            "message",
            "forget_times_cur",
            "cur_minus_forget_cur",
            "gain_times_message",
            "control_output",
        }:
            raise ValueError(f"role set mismatch at slot {slot}")
        if visit.get("_meta", {}).get("score_softmax_data_alias") != "true":
            raise ValueError(f"score/softmax data alias missing at slot {slot}")
        stack = record(visit, "normalized_state_stack")
        query = record(visit, "query")
        score_alias = record(visit, "score_node_buffer_after_softmax")
        probs = record(visit, "probabilities")
        mix = record(visit, "mix_output")
        mixed_cur = record(visit, "mixed_cur")
        if (
            stack["shape"] != (2304, 3, 8, 1)
            or query["shape"] != (2304, 1, 1, 1)
            or probs["shape"] != (3, 1, 8, 1)
            or mix["shape"] != (1, 2304, 8, 1)
        ):
            raise ValueError(f"mix tensor shapes differ at slot {slot}")
        if not np.array_equal(score_alias["values"], probs["values"]):
            raise ValueError(f"score/softmax storage alias contents differ at slot {slot}")
        states = stack["values"].reshape(8, 3, 2304).astype(np.float64)
        q = query["values"].astype(np.float64)
        scaled = np.einsum("tse,e->ts", states, q) / math.sqrt(2304)
        exps = np.exp(scaled - np.max(scaled, axis=1, keepdims=True))
        p_ref = exps / np.sum(exps, axis=1, keepdims=True)
        mix_ref = np.einsum("ts,tse->te", p_ref, states).reshape(-1)
        p_error = float(np.max(np.abs(probs["values"].astype(np.float64) - p_ref.reshape(-1))))
        mix_error = float(np.max(np.abs(mix["values"].astype(np.float64) - mix_ref)))
        if p_error > 2e-6 or mix_error > 2e-4:
            raise AssertionError(
                f"mix reference mismatch at slot {slot}: p={p_error}, mix={mix_error}"
            )
        cur = mixed_cur["values"]
        if cur.size != mix["values"].size or cur.tobytes() != mix["values"].tobytes():
            raise AssertionError(f"mix_output does not byte-match mixed_cur at slot {slot}")
        prior = record(control_visits[slot], "mixed_cur")["values"]
        if prior.tobytes() != cur.tobytes():
            raise AssertionError(f"same-run mixed_cur differs from P1.223 capture at slot {slot}")
        summaries.append(
            {
                "state_slot": int(slot),
                "states": 3,
                "tokens": 8,
                "probability_elements": int(probs["values"].size),
                "mix_elements": int(mix["values"].size),
                "probability_max_abs_error_f64": p_error,
                "mix_max_abs_error_f64": mix_error,
                "mix_output_byte_matches_mixed_cur": True,
                "matches_p1_223_mixed_cur": True,
            }
        )
    return {
        "task": "P1.263",
        "model_sha256": MODEL_SHA256,
        "source_revision": REVISION,
        "reference": "independent NumPy F64 scaled dot, stable softmax, weighted-state reduction; exact F32 bridge comparisons",
        "visits": summaries,
        "full_runtime_claim": False,
        "gpu_claim": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--control-trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = validate(args.model, args.trace, args.control_trace)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS later-pass Inkling mix formula and exact control bridge at slots 29/41")


if __name__ == "__main__":
    main()
