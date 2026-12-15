#!/usr/bin/env python3
"""Compare pinned Inkling FLASH_ATTN_EXT captures with a dense CPU reference."""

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
SLOTS = (11, 29, 41)
FLASH_NODES = ("node_2021", "node_4609", "node_7714")
TENSOR_NAMES = (
    "query",
    "key",
    "value",
    "mask",
    "sink",
    "relative_bias",
    "relative_indices",
    "output",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _open_text(path: Path):
    return gzip.open(path, "rt") if path.suffix == ".gz" else path.open()


def parse_capture(path: Path) -> tuple[dict[str, str], list[dict[str, object]]]:
    metadata: dict[str, str] = {}
    visits: list[dict[str, object]] = []
    current: dict[str, object] | None = None
    with _open_text(path) as stream:
        for line_number, line in enumerate(stream, 1):
            fields = line.rstrip("\n").split("\t", 5)
            if line_number == 1:
                if fields not in (
                    ["format", "inkling-flash-attn-capture-v1"],
                    ["format", "inkling-layer1-flash-attn-capture-v1"],
                    ["format", "inkling-layer2-flash-attn-capture-v1"],
                    ["format", "inkling-layer3-flash-attn-capture-v1"],
                    ["format", "inkling-layer4-flash-attn-capture-v1"],
                ):
                    raise ValueError("unsupported flash-attention trace format")
                metadata["format"] = fields[1]
                continue
            if fields[0] == "tensor":
                if current is None or len(fields) != 6:
                    raise ValueError(
                        f"tensor record outside visit or malformed at line {line_number}"
                    )
                name, type_name, shape_text, count_text, payload = fields[1:]
                if name in current["tensors"]:  # type: ignore[operator]
                    raise ValueError(f"duplicate tensor {name} at line {line_number}")
                shape = tuple(int(dim) for dim in shape_text.split(","))
                count = int(count_text)
                if math.prod(shape) != count:
                    raise ValueError(f"tensor element count differs at line {line_number}")
                if type_name == "i32":
                    values = np.fromiter(
                        (int(x) for x in payload.split(",")),
                        dtype=np.int32,
                        count=count,
                    )
                elif type_name in ("f32", "f16"):
                    values = np.fromiter(
                        (float.fromhex(x) for x in payload.split(",")),
                        dtype=np.float32,
                        count=count,
                    )
                else:
                    raise ValueError(f"unsupported tensor type {type_name} at line {line_number}")
                current["tensors"][name] = {  # type: ignore[index]
                    "type": type_name,
                    "shape": shape,
                    "values": values,
                }
                continue
            if len(fields) != 2:
                raise ValueError(f"malformed trace field at line {line_number}")
            key, value = fields
            if key == "visit_index":
                current = {"visit_index": int(value), "tensors": {}}
                visits.append(current)
            elif current is not None:
                if key in current:
                    raise ValueError(f"duplicate visit field {key} at line {line_number}")
                current[key] = value
            elif key not in metadata:
                metadata[key] = value
            else:
                raise ValueError(f"duplicate metadata {key} at line {line_number}")
    return metadata, visits


def _tensor(
    visit: dict[str, object],
    name: str,
    expected_type: str,
    expected_shape: tuple[int, ...],
) -> np.ndarray:
    record = visit["tensors"].get(name)  # type: ignore[attr-defined]
    if record is None:
        raise ValueError(f"missing {name} tensor at visit {visit['visit_index']}")
    if record["type"] != expected_type or record["shape"] != expected_shape:
        raise ValueError(
            f"unexpected {name} contract at visit {visit['visit_index']}: "
            f"{record['type']} {record['shape']}"
        )
    # GGML's dim-0 is contiguous, so reverse its ne vector for NumPy C-order.
    return np.asarray(record["values"]).reshape(tuple(reversed(expected_shape)))


def dense_reference(visit: dict[str, object]) -> np.ndarray:
    q = _tensor(visit, "query", "f32", (128, 8, 24, 1)).astype(np.float64)
    k = _tensor(visit, "key", "f16", (128, 256, 8, 1)).astype(np.float64)
    v = _tensor(visit, "value", "f16", (128, 256, 8, 1)).astype(np.float64)
    mask = _tensor(visit, "mask", "f16", (256, 8, 1, 1)).astype(np.float64)
    sink = _tensor(visit, "sink", "f32", (24, 1, 1, 1)).astype(np.float64).reshape(-1)
    bias = _tensor(visit, "relative_bias", "f32", (1025, 24, 8, 1)).astype(np.float64)
    indices = _tensor(visit, "relative_indices", "i32", (256, 8, 1, 1))

    q = q[0]  # [24 query heads, 8 tokens, 128 dim]
    k = k[0]  # [8 KV heads, 256 positions, 128 dim]
    v = v[0]
    mask = mask[0, 0]  # [8 tokens, 256 positions]
    bias = bias[0]  # [8 tokens, 24 heads, 1025 bins]
    indices = indices[0, 0]

    scale = np.float32(float.fromhex(visit["scale_hex"]))  # type: ignore[arg-type]
    max_bias = float.fromhex(visit["max_bias_hex"])  # type: ignore[arg-type]
    softcap = np.float32(float.fromhex(visit["logit_softcap_hex"]))  # type: ignore[arg-type]
    n_head_log2 = 1 << math.floor(math.log2(q.shape[0]))
    m0 = 2.0 ** (-max_bias / n_head_log2)
    m1 = 2.0 ** (-(max_bias / 2.0) / n_head_log2)
    result = np.zeros((8, 24, 128), dtype=np.float64)

    for token in range(8):
        for head in range(24):
            if max_bias > 0.0:
                slope = (
                    m0 ** (head + 1) if head < n_head_log2 else m1 ** (2 * (head - n_head_log2) + 1)
                )
            else:
                slope = 1.0
            kv_head = head // 3  # 24 query heads broadcast over 8 KV heads.
            bins = indices[token]
            if np.any((bins < 0) | (bins >= 1025)):
                raise ValueError("relative-position index is out of table range")
            bias_mask = (mask[token] + bias[token, head, bins]) * slope
            adjusted_scale = float(scale) / float(softcap) if softcap != 0.0 else float(scale)
            scores = (k[kv_head] @ q[head, token]) * adjusted_scale
            if softcap != 0.0:
                scores = float(softcap) * np.tanh(scores)
            scores = scores + bias_mask
            valid = np.isfinite(scores)
            if not np.any(valid):
                maximum = sink[head]
            else:
                maximum = max(float(np.max(scores[valid])), float(sink[head]))
            weights = np.zeros(256, dtype=np.float64)
            weights[valid] = np.exp(scores[valid] - maximum)
            sink_weight = math.exp(float(sink[head]) - maximum)
            denominator = float(np.sum(weights)) + sink_weight
            result[token, head] = (weights @ v[kv_head]) / denominator
    return result.astype(np.float32)


def validate(
    metadata: dict[str, str],
    visits: list[dict[str, object]],
    model_hash: str,
    atol: float,
) -> dict[str, object]:
    if (
        metadata.get("source_revision") != SOURCE_REVISION
        or metadata.get("prompt_token_count") != "8"
    ):
        raise ValueError("pinned source or prompt contract differs")
    if model_hash != MODEL_SHA256:
        raise ValueError("model SHA256 differs from the pinned IQ3_S artifact")
    if len(visits) != 3:
        raise ValueError(f"expected three attention visits, found {len(visits)}")
    results = []
    for index, visit in enumerate(visits):
        if (visit["visit_index"], visit["state_slot"], visit["flash_node"]) != (
            index,
            str(SLOTS[index]),
            FLASH_NODES[index],
        ):
            raise ValueError(f"visit mapping differs at index {index}")
        if (
            not math.isclose(
                float.fromhex(visit["scale_hex"]),  # type: ignore[arg-type]
                float(np.float32(1 / math.sqrt(128))),
                abs_tol=1e-9,
            )
            or float.fromhex(visit["max_bias_hex"]) != 0.0  # type: ignore[arg-type]
            or float.fromhex(visit["logit_softcap_hex"]) != 0.0  # type: ignore[arg-type]
            or int(visit["flash_precision"]) != 10  # type: ignore[call-overload]
        ):
            raise ValueError(f"flash operator parameter contract differs at visit {index}")
        actual = _tensor(visit, "output", "f32", (128, 24, 8, 1))[0]
        expected = dense_reference(visit)
        error = np.abs(actual - expected)
        max_error = float(np.max(error))
        if max_error > atol:
            raise AssertionError(
                f"fused attention differs at slot {SLOTS[index]}: max abs error {max_error}"
            )
        results.append(
            {
                "visit_index": index,
                "state_slot": SLOTS[index],
                "flash_node": FLASH_NODES[index],
                "output_elements": int(actual.size),
                "maximum_absolute_error": max_error,
                "mean_absolute_error": float(np.mean(error)),
                "within_absolute_tolerance": True,
            }
        )
    return {
        "task": "P1.212",
        "source_revision": SOURCE_REVISION,
        "model_sha256": model_hash,
        "reference": "independent dense F64 attention with indexed relative bias and explicit zero sink",
        "absolute_tolerance": atol,
        "visits": results,
        "all_three_visits_validated": True,
        "full_runtime_claim": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--atol", type=float, default=5e-4)
    args = parser.parse_args()
    metadata, visits = parse_capture(args.capture)
    result = validate(metadata, visits, sha256_file(args.model), args.atol)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    worst = max(row["maximum_absolute_error"] for row in result["visits"])  # type: ignore[attr-defined]
    print(
        f"PASS fused flash attention vs dense reference; slots 11/29/41; worst max abs error {worst:.6g}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
