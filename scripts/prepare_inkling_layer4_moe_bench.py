#!/usr/bin/env python3
"""Pack pinned P1.436 captures and selected weights for the native benchmark."""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np
from verify_inkling_layer4_iq2_xxs_gate_up import load_weights as load_iq2_weights
from verify_inkling_layer4_iq4_nl_down import load_weights as load_iq4_weights
from verify_inkling_layer4_moe_ffn import parse_stage, read_capture

TOKEN_COUNT = 8
TOP_K = 8
GATE_INPUT_WIDTH = 2304
GATE_OUTPUT_WIDTH = 2304
DOWN_INPUT_WIDTH = 1152
DOWN_OUTPUT_WIDTH = 2304
IQ2_EXPERT_BYTES = 2304 * (2304 // 256) * 66
IQ4_EXPERT_BYTES = 2304 * (1152 // 32) * 18
MAGIC = b"P1B43601"


def write_exact(stream, payload: bytes) -> None:
    if stream.write(payload) != len(payload):
        raise OSError("short write while creating benchmark bundle")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--gate-input", type=Path, required=True)
    parser.add_argument("--gate-weights", type=Path, required=True)
    parser.add_argument("--down-weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    metadata, stages = read_capture(args.capture)
    if (
        metadata.get("format") != "inkling-layer4-moe-ffn-v1"
        or metadata.get("source_revision") != "171527522610996f5f0acf12334e185156ca8f44"
        or metadata.get("prompt") != "What is 1 + 1?"
        or metadata.get("position_ids") != "0,1,2,3,4,5,6,7"
        or metadata.get("visit") != "0"
        or metadata.get("slot") != "0"
    ):
        raise ValueError("benchmark capture is not the pinned P1.433 fixture")
    ids = np.asarray(
        parse_stage("selected_experts", stages["selected_experts"]), dtype="<i4"
    )
    weights = np.asarray(
        parse_stage("scaled_weights", stages["scaled_weights"]), dtype="<f4"
    )
    unique_ids = sorted(set(map(int, ids)))
    gate_weights = load_iq2_weights(args.gate_weights, set(unique_ids))
    down_weights = load_iq4_weights(args.down_weights, set(unique_ids))
    gate_input = args.gate_input.read_bytes()
    if len(gate_input) != TOKEN_COUNT * GATE_INPUT_WIDTH * 4:
        raise ValueError("gate input export size differs from P1.436 contract")

    expected = (
        np.asarray(parse_stage("gate_up", stages["gate_up"]), dtype="<f4"),
        np.asarray(parse_stage("situ", stages["situ"]), dtype="<f4"),
        np.asarray(parse_stage("down", stages["down"]), dtype="<f4"),
        np.asarray(
            parse_stage("weighted_experts", stages["weighted_experts"]), dtype="<f4"
        ),
        np.asarray(parse_stage("moe_output", stages["moe_output"]), dtype="<f4"),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("wb") as stream:
        write_exact(stream, MAGIC)
        write_exact(
            stream,
            struct.pack(
                "<8I",
                TOKEN_COUNT,
                TOP_K,
                128,
                GATE_INPUT_WIDTH,
                GATE_OUTPUT_WIDTH,
                DOWN_INPUT_WIDTH,
                DOWN_OUTPUT_WIDTH,
                len(unique_ids),
            ),
        )
        write_exact(stream, gate_input)
        write_exact(stream, ids.tobytes())
        write_exact(stream, weights.tobytes())
        for expert_id in unique_ids:
            gate = gate_weights[expert_id]
            down = down_weights[expert_id]
            if len(gate) != IQ2_EXPERT_BYTES or len(down) != IQ4_EXPERT_BYTES:
                raise ValueError(
                    f"expert {expert_id} payload size differs from contract"
                )
            write_exact(stream, struct.pack("<iQQ", expert_id, len(gate), len(down)))
            write_exact(stream, gate)
            write_exact(stream, down)
        for array in expected:
            write_exact(stream, np.ascontiguousarray(array).tobytes())
    print(
        f"wrote {args.out} ({args.out.stat().st_size} bytes), experts={len(unique_ids)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
