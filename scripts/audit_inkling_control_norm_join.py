#!/usr/bin/env python3
"""Audit exact later-pass control-to-FFN-RMS input joins across pinned captures."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from verify_inkling_ffn_multivisit_mix import MODEL_SHA256, REVISION
from verify_inkling_ffn_multivisit_mix import parse as parse_mix
from verify_inkling_ffn_norm_capture import parse as parse_norm

SLOTS = ("29", "41")
ELEMENTS = 2304 * 8


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def audit(
    model: Path, mix_trace: Path, norm_trace: Path, model_identity_verified: bool = False
) -> dict:
    if not model_identity_verified and sha256(model) != MODEL_SHA256:
        raise ValueError("pinned model hash mismatch")
    mix_meta, mix_visits = parse_mix(mix_trace, "inkling-ffn-control-capture-v2")
    norm_meta, norm_visits = parse_norm(norm_trace, "inkling-ffn-norm-capture-v1")
    for metadata in (mix_meta, norm_meta):
        if metadata.get("source_revision") != REVISION or metadata.get("prompt_token_count") != "8":
            raise ValueError("source revision or prompt mismatch")
    if mix_meta.get("state_slots") != ",".join(SLOTS) or norm_meta.get(
        "state_slots"
    ) != "11," + ",".join(SLOTS):
        raise ValueError("capture state-slot metadata differs")
    if set(mix_visits) != set(SLOTS) or set(norm_visits) != {"11", *SLOTS}:
        raise ValueError("captured visit set differs")

    results = []
    for slot in SLOTS:
        control_record = mix_visits[slot].get("control_output")
        norm_input = norm_visits[slot]["roles"].get("norm_input")
        norm_output = norm_visits[slot]["roles"].get("norm_output")
        if control_record is None or norm_input is None or norm_output is None:
            raise ValueError(f"control/RMS tensor missing at slot {slot}")
        control = control_record["values"]
        rms_input = norm_input["values"]
        rms_output = norm_output["values"]
        for name, values in (
            ("control output", control),
            ("RMS input", rms_input),
            ("RMS output", rms_output),
        ):
            if values is None or values.dtype.name != "float32" or values.size != ELEMENTS:
                raise ValueError(f"{name} type/count differs at slot {slot}")
        if control.tobytes() != rms_input.tobytes():
            raise AssertionError(f"later-pass control output differs from RMS input at slot {slot}")
        results.append(
            {
                "state_slot": int(slot),
                "elements": ELEMENTS,
                "control_to_rms_input_bitwise": True,
                "rms_output_elements": int(rms_output.size),
            }
        )

    return {
        "task": "P1.264",
        "model_sha256": MODEL_SHA256,
        "source_revision": REVISION,
        "mix_trace_sha256": sha256(mix_trace),
        "norm_trace_sha256": sha256(norm_trace),
        "joins": results,
        "downstream": "P1.225 validates F64 RMS arithmetic; P1.226 validates learned norm weighting; P1.261 bridges normalized weighted activations into the validated C FFN branch",
        "integration_gap": "existing P1.261 harness uses pinned P1.226/P1.244 files; a single command that first checks this new mix/control capture and then runs that C branch is not yet present",
        "full_runtime_claim": False,
        "gpu_claim": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--mix-trace", type=Path, required=True)
    parser.add_argument("--norm-trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.model, args.mix_trace, args.norm_trace)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS later-pass control-to-FFN-RMS input join at slots 29/41")


if __name__ == "__main__":
    main()
