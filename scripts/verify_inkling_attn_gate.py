#!/usr/bin/env python3
"""Validate captured Inkling attention gates and gated attention composition."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
from typing import cast

import numpy as np
from verify_inkling_flash_attn import dense_reference, parse_capture

MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
SOURCE_REVISION = "171527522610996f5f0acf12334e185156ca8f44"
SLOTS = (11, 29, 41)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_gate_projections(path: Path) -> list[np.ndarray]:
    rows: list[np.ndarray] = []
    record: dict[str, str] | None = None
    with path.open() as stream:
        for line in stream:
            key, sep, value = line.rstrip("\n").partition("\t")
            if not sep:
                continue
            if key == "record_start":
                if record and record.get("weight_name") == "blk.11.attn_gate.weight":
                    rows.append(
                        np.fromiter(
                            (float.fromhex(x) for x in record["projection_hex"].split(",")),
                            dtype=np.float32,
                        )
                    )
                record = {"record_start": value}
            elif record is not None and key in (
                "weight_name",
                "projection_hex",
                "input_width",
                "output_width",
            ):
                record[key] = value
    if record and record.get("weight_name") == "blk.11.attn_gate.weight":
        rows.append(
            np.fromiter(
                (float.fromhex(x) for x in record["projection_hex"].split(",")), dtype=np.float32
            )
        )
    if len(rows) != 3 or any(row.shape != (3072,) for row in rows):
        raise ValueError(
            f"expected three layer-11 Q6_K gate projections, found {[r.size for r in rows]}"
        )
    return rows


def parse_gate_capture(path: Path) -> list[dict[str, object]]:
    visits_by_index: dict[int, dict[str, object]] = {}
    current: dict[str, object] | None = None
    metadata: dict[str, str] = {}
    stream_opener = gzip.open if path.suffix == ".gz" else open
    with stream_opener(path, "rt") as stream:
        header = next(stream, "").rstrip("\n")
        if header != "format\tinkling-attn-gate-v1":
            raise ValueError("unsupported gate trace format")
        for line_number, line in enumerate(stream, 2):
            key, sep, value = line.rstrip("\n").partition("\t")
            if not sep:
                raise ValueError(f"malformed capture at line {line_number}")
            if key == "visit":
                index = int(value)
                current = visits_by_index.setdefault(index, {"visit": index, "tensors": {}})
            elif key == "stage":
                if current is None:
                    raise ValueError("stage before visit")
                current["current_stage"] = value
            elif key == "shape":
                current["shape"] = tuple(int(x) for x in value.split(","))  # type: ignore[index]
            elif key == "values_hex":
                stage = current["current_stage"]  # type: ignore[index]
                shape = current["shape"]  # type: ignore[index]
                values = np.fromiter((float.fromhex(x) for x in value.split(",")), dtype=np.float32)
                if math.prod(shape) != values.size:  # type: ignore[arg-type]
                    raise ValueError(
                        f"element count mismatch for {stage} at visit {current['visit']}"  # type: ignore[index]
                    )
                current["tensors"][stage] = (shape, values)  # type: ignore[index]
            elif key in ("slot", "node"):
                current[key] = value  # type: ignore[index]
            elif current is None and key in ("source_revision", "prompt", "prompt_token_count"):
                metadata[key] = value
            else:
                raise ValueError(f"unexpected field {key} at line {line_number}")
    visits = [visits_by_index[i] for i in sorted(visits_by_index)]
    if len(visits) != 3:
        raise ValueError(f"expected three visits, found {len(visits)}")
    if (
        metadata.get("source_revision") != SOURCE_REVISION
        or metadata.get("prompt_token_count") != "8"
    ):
        raise ValueError("gate capture source or prompt contract differs")
    return visits


def _last(
    values: tuple[tuple[int, ...], np.ndarray], expected_shape: tuple[int, ...]
) -> np.ndarray:
    shape, flat = values
    if shape != expected_shape:
        raise ValueError(f"expected shape {expected_shape}, found {shape}")
    array: np.ndarray = flat.reshape(tuple(reversed(shape)))
    while array.ndim > 2 and array.shape[0] == 1:
        array = array[0]
    return cast("np.ndarray", array[-1])


def validate(
    gate_visits: list[dict[str, object]],
    flash_metadata: dict[str, str],
    flash_visits: list[dict[str, object]],
    prior_q6_projection: list[np.ndarray],
    model_hash: str,
    gate_atol: float,
    mul_atol: float,
) -> dict[str, object]:
    if model_hash != MODEL_SHA256 or flash_metadata.get("source_revision") != SOURCE_REVISION:
        raise ValueError("pinned model/source contract differs")
    results = []
    for i, (visit, q6_projection) in enumerate(zip(gate_visits, prior_q6_projection, strict=True)):
        if visit.get("visit") != i or visit.get("slot") != str(SLOTS[i]):
            raise ValueError(f"visit/slot mapping differs at index {i}")
        tensors = visit["tensors"]
        if set(tensors) != {"flash", "gate_preact", "gate_sigmoid", "gated_attention"}:  # type: ignore[call-overload]
            raise ValueError(f"incomplete capture at slot {SLOTS[i]}")
        pre = _last(tensors["gate_preact"], (3072, 8, 1, 1))  # type: ignore[index]
        sigmoid = _last(tensors["gate_sigmoid"], (3072, 8, 1, 1))  # type: ignore[index]
        gated = _last(tensors["gated_attention"], (3072, 8, 1, 1))  # type: ignore[index]
        q6_error = float(np.max(np.abs(pre - q6_projection)))
        sigmoid_ref = (1.0 / (1.0 + np.exp(-pre.astype(np.float64)))).astype(np.float32)
        sigmoid_error = float(np.max(np.abs(sigmoid - sigmoid_ref)))

        dense = dense_reference(flash_visits[i])[-1].reshape(-1)
        captured_flash = _last(tensors["flash"], (128, 24, 8, 1)).reshape(-1)  # type: ignore[index]
        dense_flash_error = float(np.max(np.abs(captured_flash - dense)))
        gated_ref = (dense.astype(np.float64) * sigmoid_ref.astype(np.float64)).astype(np.float32)
        gated_error = float(np.max(np.abs(gated - gated_ref)))
        if (
            q6_error > gate_atol
            or sigmoid_error > gate_atol
            or dense_flash_error > gate_atol
            or gated_error > mul_atol
        ):
            raise AssertionError(f"gate composition failed at slot {SLOTS[i]}")
        results.append(
            {
                "visit_index": i,
                "state_slot": SLOTS[i],
                "gate_projection_vs_prior_validated_q6_max_abs_error": q6_error,
                "sigmoid_vs_independent_f64_max_abs_error": sigmoid_error,
                "same_run_flash_vs_dense_reference_max_abs_error": dense_flash_error,
                "gated_attention_vs_dense_attention_times_sigmoid_max_abs_error": gated_error,
                "elements": 3072,
            }
        )
    return {
        "task": "P1.214",
        "model_sha256": model_hash,
        "source_revision": SOURCE_REVISION,
        "reference": "validated P1.177 Q6_K projection + independent F64 sigmoid and P1.212 dense attention",
        "gate_absolute_tolerance": gate_atol,
        "gated_multiply_absolute_tolerance": mul_atol,
        "visits": results,
        "all_three_gate_chains_validated": True,
        "full_runtime_claim": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--flash-capture", type=Path, required=True)
    parser.add_argument("--q6-capture", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gate-atol", type=float, default=2e-5)
    parser.add_argument("--mul-atol", type=float, default=2e-5)
    args = parser.parse_args()
    flash_metadata, flash_visits = parse_capture(args.flash_capture)
    gate_visits = parse_gate_capture(args.capture)
    q6 = read_gate_projections(args.q6_capture)
    result = validate(
        gate_visits,
        flash_metadata,
        flash_visits,
        q6,
        sha256_file(args.model),
        args.gate_atol,
        args.mul_atol,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    worst = max(
        r["gated_attention_vs_dense_attention_times_sigmoid_max_abs_error"]
        for r in result["visits"]  # type: ignore[attr-defined]
    )
    print(f"PASS layer-11 gate composition slots 11/29/41; worst max abs error {worst:.6g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
