#!/usr/bin/env python3
"""Compare a future llm.asm top-k output record against pinned CPU reference logits."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from verify_inkling_logits_fixture import validate_fixture


def parse_reference(raw: bytes) -> dict[int, dict]:
    lines = raw.decode("utf-8").splitlines()
    positions: dict[int, dict] = {}
    for line in lines:
        columns = line.split("\t")
        if columns[0] == "logit":
            _, position, rank, token_id, logit = columns
            record = positions.setdefault(int(position), {"topk": [], "greedy": None})
            record["topk"].append(
                {"rank": int(rank), "token_id": int(token_id), "logit": float(logit)}
            )
        elif columns[0] == "greedy_token":
            _, position, token_id = columns
            positions.setdefault(int(position), {"topk": [], "greedy": None})["greedy"] = int(
                token_id
            )
    return positions


def compare_candidate(
    candidate: dict,
    mode: str,
    reference_manifest: dict,
    model_manifest: dict,
    tokenizer_contract: dict,
    base_tsv: bytes,
    adapter_tsv: bytes,
    atol: float,
    rtol: float,
) -> dict:
    if not math.isfinite(atol) or not math.isfinite(rtol) or atol < 0 or rtol < 0:
        raise ValueError("tolerances must be finite nonnegative numbers")
    if mode not in ("base", "adapter"):
        raise ValueError("mode must be base or adapter")
    # Refuse mutated reference inputs before comparing candidate output.
    validate_fixture(reference_manifest, model_manifest, tokenizer_contract, base_tsv, adapter_tsv)
    expected = reference_manifest["model"]
    adapter = reference_manifest["adapter"] if mode == "adapter" else None
    if (
        candidate.get("schema") != "llm.asm.inkling-topk-candidate"
        or candidate.get("schema_version") != 1
        or candidate.get("runtime", {}).get("engine") != "llm.asm"
        or candidate.get("model", {}).get("file") != expected["file"]
        or candidate.get("model", {}).get("sha256") != expected["sha256"]
        or candidate.get("input", {}).get("token_ids") != reference_manifest["input"]["token_ids"]
    ):
        raise ValueError("candidate runtime, model identity, or input tokens differ from reference")
    expected_adapter = (
        {"file": adapter["file"], "sha256": adapter["sha256"], "scale": adapter["scale"]}
        if adapter
        else {"file": None, "sha256": None, "scale": 0.0}
    )
    if candidate.get("adapter") != expected_adapter:
        raise ValueError("candidate adapter identity/scale differs from requested reference mode")
    golden_raw = base_tsv if mode == "base" else adapter_tsv
    golden = parse_reference(golden_raw)
    outputs = candidate.get("outputs")
    if not isinstance(outputs, list) or len(outputs) != len(golden):
        raise ValueError("candidate must provide all three prompt/decode positions")
    observed = {item.get("position"): item for item in outputs}
    if set(observed) != set(golden):
        raise ValueError("candidate positions do not match the golden fixture")
    compared = 0
    max_abs_error = 0.0
    for position, expected_output in golden.items():
        actual = observed[position]
        rows = actual.get("topk")
        if not isinstance(rows, list) or len(rows) != 16:
            raise ValueError(f"candidate position {position} must contain 16 top-k rows")
        by_rank = {row.get("rank"): row for row in rows}
        if set(by_rank) != set(range(16)):
            raise ValueError(f"candidate position {position} has missing or duplicate ranks")
        for gold in expected_output["topk"]:
            row = by_rank[gold["rank"]]
            value = row.get("logit")
            if (
                row.get("token_id") != gold["token_id"]
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(
                    f"candidate token/logit is invalid at position {position}, rank {gold['rank']}"
                )
            error = abs(float(value) - gold["logit"])
            max_abs_error = max(max_abs_error, error)
            if error > atol + rtol * abs(gold["logit"]):
                raise ValueError(
                    f"logit tolerance failed at position {position}, rank {gold['rank']}: {error}"
                )
            compared += 1
        if actual.get("greedy_token_id") != expected_output["greedy"]:
            raise ValueError(f"greedy token differs at position {position}")
    return {
        "schema": "llm.asm.inkling-topk-comparison",
        "schema_version": 1,
        "mode": mode,
        "positions_compared": len(golden),
        "logits_compared": compared,
        "atol": atol,
        "rtol": rtol,
        "max_abs_error": max_abs_error,
        "topk_tokens_match": True,
        "greedy_tokens_match": True,
        "candidate_execution_performed": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-manifest", type=Path, required=True)
    parser.add_argument("--model-manifest", type=Path, required=True)
    parser.add_argument("--tokenizer-contract", type=Path, required=True)
    parser.add_argument("--base-tsv", type=Path, required=True)
    parser.add_argument("--adapter-tsv", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--mode", choices=("base", "adapter"), required=True)
    parser.add_argument("--atol", type=float, required=True)
    parser.add_argument("--rtol", type=float, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = compare_candidate(
        json.loads(args.candidate.read_text()),
        args.mode,
        json.loads(args.fixture_manifest.read_text()),
        json.loads(args.model_manifest.read_text()),
        json.loads(args.tokenizer_contract.read_text()),
        args.base_tsv.read_bytes(),
        args.adapter_tsv.read_bytes(),
        args.atol,
        args.rtol,
    )
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"PASS: {result['logits_compared']} logits compared; no model execution performed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
