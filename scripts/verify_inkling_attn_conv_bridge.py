#!/usr/bin/env python3
"""Bind the validated Q8_0 attention projection to the validated recurrent conv path."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from verify_inkling_attn_output_projection import matrix, parse_capture
from verify_inkling_conv_trace import parse_trace, values

MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
SLOTS = (11, 29, 41)


def validate(
    projection_visits: list[dict[str, object]],
    conv_paths: list[Path],
    p215_path: Path,
    p202_path: Path,
    p203_path: Path,
) -> dict[str, object]:
    p215 = json.loads(p215_path.read_text())
    p202 = json.loads(p202_path.read_text())
    p203 = json.loads(p203_path.read_text())
    if (
        p215.get("model_sha256") != MODEL_SHA256
        or p202.get("model_sha256") != MODEL_SHA256
        or p203.get("model_sha256") != MODEL_SHA256
    ):
        raise ValueError("prior validation model hash mismatch")
    if (
        p202.get("one_state_allocation_across_passes") is not False
        or p203.get("one_state_allocation_across_passes") is not True
    ):
        raise ValueError("P1.202/P1.203 state-ownership evidence differs")
    if len(conv_paths) != 3 or len(projection_visits) != 3:
        raise ValueError("expected three projection and convolution visits")
    result = []
    for i, (projection, path) in enumerate(zip(projection_visits, conv_paths, strict=True)):
        record = parse_trace(path)
        slot = SLOTS[i]
        if (
            record["weight_name"] != "blk.11.attn_post_conv.weight"
            or int(record["physical_layer"]) != 11
            or int(record["pass_index"]) != i
            or int(record["state_slot"]) != slot
            or int(record["channel_offset"]) != 2048
            or int(record["channels"]) != 2304
            or int(record["token_count"]) != 8
            or record["prompt"] != "What is 1 + 1?"
            or int(record["prompt_token_count"]) != 8
        ):
            raise ValueError(f"P1.202 convolution binding mismatch at slot {slot}")
        projection_out = matrix(projection["tensors"]["projection_output"], (2304, 8)).astype(  # type: ignore[index]
            np.float32
        )
        conv_input = np.asarray(values(record, "current_hex"), dtype=np.float32).reshape(8, 2304)
        if (
            projection_out.shape != conv_input.shape
            or projection_out.tobytes() != conv_input.tobytes()
        ):
            raise AssertionError(
                f"Q8_0 projection output differs from attn_post_conv input at slot {slot}"
            )
        conv_output = values(record, "convolution_hex")
        if len(conv_output) != 8 * 2304:
            raise ValueError(f"P1.202 convolution output size mismatch at slot {slot}")
        shared = p202["visits"][i]
        sequence = p203["visits"][i]
        for item in (shared, sequence):
            if (item["pass_index"], item["physical_layer"], item["state_slot"]) != (i, 11, slot):
                raise ValueError("P1.202/P1.203 visit identity mismatch")
            role = item["roles"]["attn_post"]
            if role["offset"] != 2048 or role["end"] != 4352 or not role["outside_slice_unchanged"]:
                raise ValueError("attention-output convolution state-slice evidence failed")
        result.append(
            {
                "pass_index": i,
                "state_slot": slot,
                "projection_values": int(projection_out.size),
                "projection_to_convolution_input_bitwise_equal": True,
                "convolution_output_values": len(conv_output),
                "p1_202_max_absolute_error": shared["roles"]["attn_post"]["max_abs_error"],
                "p1_203_max_absolute_error": sequence["roles"]["attn_post"]["max_abs_error"],
                "state_slice_isolated": True,
            }
        )
    return {
        "task": "P1.216",
        "model_sha256": MODEL_SHA256,
        "reference": "bitwise bridge from P1.215 Q8_0 projection to P1.202 recurrent-convolution inputs; P1.202/P1.203 checked C state-transition evidence",
        "visits": result,
        "projection_to_convolution_bridge_validated": True,
        "cross_pass_state_continuity_validated_by_p1_203": True,
        "full_runtime_claim": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--projection-capture", type=Path, required=True)
    parser.add_argument("--p215-validation", type=Path, required=True)
    parser.add_argument("--p202-validation", type=Path, required=True)
    parser.add_argument("--p203-validation", type=Path, required=True)
    parser.add_argument("--conv-capture", type=Path, nargs=3, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    _, visits = parse_capture(args.projection_capture)
    result = validate(
        visits, args.conv_capture, args.p215_validation, args.p202_validation, args.p203_validation
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS Q8_0 attention projection to recurrent convolution bridge; slots 11/29/41")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
