#!/usr/bin/env python3
"""Extract bounded first/last-token route outputs from an upstream IQ4_NL trace."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from test_q5_k_q8_k_matvec import MODEL_SHA256
from verify_inkling_iq4_nl_moe_trace import FORMAT, parse_trace

REVISION = "171527522610996f5f0acf12334e185156ca8f44"
PROMPT = "What is 1 + 1?"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract(
    source: Path,
    final_reference: Path,
    output: Path,
    include_activations: bool = False,
    requested_positions: list[int] | None = None,
) -> dict:
    final_header, final_records = parse_trace(final_reference)
    if final_header["prompt"] != PROMPT or len(final_records) != 45:
        raise ValueError("final-token source reference differs from the pinned fixture")
    source_hash = sha256(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    header: dict[str, str] = {}
    current: dict[str, str] | None = None
    records = 0
    with source.open() as inp, output.open("w") as out:
        if inp.readline().rstrip("\n") != f"format\t{FORMAT}":
            raise ValueError("unsupported source trace format")
        for line in inp:
            key, sep, value = line.rstrip("\n").partition("\t")
            if not sep:
                raise ValueError("malformed source trace")
            if key == "record_start":
                if current is not None or value != str(records):
                    raise ValueError("nested or out-of-order source record")
                current = {}
                continue
            target = header if current is None else current
            if key in target:
                raise ValueError(f"duplicate source field {key}")
            target[key] = value
            if key != "projection_hex":
                continue
            record = current
            assert record is not None  # narrow for mypy
            index = records
            records += 1
            if int(record.get("token_slots", -1)) != int(header["prompt_token_count"]):
                raise ValueError("source capture does not cover all prompt token slots")
            selections = int(record["selection_count"])
            prompt_tokens = int(header["prompt_token_count"])
            positions = (
                requested_positions if requested_positions is not None else [0, prompt_tokens - 1]
            )
            if (
                not positions
                or positions != sorted(set(positions))
                or positions[0] < 0
                or positions[-1] >= prompt_tokens
            ):
                raise ValueError(
                    "requested token positions must be unique, increasing and in range"
                )
            rows = int(record["output_width"])
            ids = record["expert_ids"].split(",")
            projections = value.split(",")
            if (
                len(ids) != selections * prompt_tokens
                or len(projections) != selections * prompt_tokens * rows
            ):
                raise ValueError(f"source record payload length mismatch at graph node {index}")
            last_start = (prompt_tokens - 1) * selections
            reference = final_records[index]
            final_ids = reference["expert_ids"].split(",")
            final_values = reference["projection_hex"].split(",")
            activation_values = (
                record.get("activation_hex", "").split(",") if include_activations else []
            )
            if (
                record["weight_name"] != reference["weight_name"]
                or ids[last_start:] != final_ids
                or projections[last_start * rows :] != final_values
            ):
                raise ValueError(
                    f"last token differs from pinned final-token trace at node {index}"
                )
            if include_activations:
                width = int(record["input_width"])
                if len(activation_values) != selections * int(header["prompt_token_count"]) * width:
                    raise ValueError(f"activation payload length mismatch at graph node {index}")
                if activation_values[last_start * width :] != reference["activation_hex"].split(
                    ","
                ):
                    raise ValueError(
                        f"last-token activation differs from pinned reference at node {index}"
                    )

            picked_ids = [
                item
                for position in positions
                for item in ids[position * selections : (position + 1) * selections]
            ]
            picked_values = [
                item
                for position in positions
                for item in projections[
                    position * selections * rows : (position + 1) * selections * rows
                ]
            ]
            picked_activations = []
            if include_activations:
                width = int(record["input_width"])
                picked_activations = [
                    item
                    for position in positions
                    for item in activation_values[
                        position * selections * width : (position + 1) * selections * width
                    ]
                ]
            out_fields = {
                "weight_name": record["weight_name"],
                "weight_ggml_type_id": record["weight_ggml_type_id"],
                "input_width": record["input_width"],
                "output_width": record["output_width"],
                "expert_count": record["expert_count"],
                "selection_count": str(selections),
                "token_indices": ",".join(map(str, positions)),
                "expert_ids": ",".join(picked_ids),
            }
            if include_activations:
                out_fields["activation_hex"] = ",".join(picked_activations)
            out_fields["projection_hex"] = ",".join(picked_values)
            if current is None:
                raise ValueError("internal source record state error")
            if records == 1:
                trace_format = (
                    "inkling-iq4-nl-projection-routes-v1"
                    if include_activations
                    else "inkling-iq4-nl-dispatch-traces-v1"
                )
                out.write(f"format\t{trace_format}\n")
                for k, v in (
                    ("source_capture_sha256", source_hash),
                    ("model_sha256", MODEL_SHA256),
                    ("pinned_llama_cpp_revision", REVISION),
                    ("prompt", header["prompt"]),
                    ("prompt_token_count", header["prompt_token_count"]),
                    ("captured_token_indices", ",".join(map(str, positions))),
                    ("capture_count", header["capture_count"]),
                ):
                    out.write(f"{k}\t{v}\n")
            out.write(f"record_start\t{index}\n")
            for k, v in out_fields.items():
                out.write(f"{k}\t{v}\n")
            current = None
    if records != 45 or int(header.get("capture_count", -1)) != records:
        raise ValueError("source graph coverage differs from expected IQ4_NL capture")
    return {
        "source_capture_sha256": source_hash,
        "bounded_trace_sha256": sha256(output),
        "model_sha256": MODEL_SHA256,
        "records": records,
        "captured_token_indices": positions,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-trace", type=Path, required=True)
    parser.add_argument("--final-token-reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--include-activations",
        action="store_true",
        help="retain the bounded first/last token input vectors for operator validation",
    )
    parser.add_argument(
        "--token-indices",
        default="first,last",
        help="comma-separated positions or 'all' (default: first,last)",
    )
    args = parser.parse_args()
    final_header, _ = parse_trace(args.final_token_reference)
    prompt_token_count = int(final_header["prompt_token_count"])
    if args.token_indices == "all":
        positions = list(range(prompt_token_count))
    elif args.token_indices == "first,last":
        positions = [0, prompt_token_count - 1]
    else:
        positions = [int(value) for value in args.token_indices.split(",")]
    result = extract(
        args.source_trace, args.final_token_reference, args.out, args.include_activations, positions
    )
    print(
        f"PASS bounded multi-token capture: {result['records']} nodes, "
        f"token positions {result['captured_token_indices']}, sha256 {result['bounded_trace_sha256']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
