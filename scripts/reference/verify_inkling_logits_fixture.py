#!/usr/bin/env python3
"""Verify pinned upstream Inkling base/adapter logit fixture integrity only."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


LLAMA_COMMIT = "171527522610996f5f0acf12334e185156ca8f44"


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def inspect_tsv(
    raw: bytes, adapter_label: str, expected_prompt: str, expected_ids: list[int]
) -> dict:
    try:
        rows = [line.split("\t") for line in raw.decode("utf-8").splitlines()]
    except UnicodeDecodeError as exc:
        raise ValueError("fixture TSV is not UTF-8") from exc
    if len(rows) < 1 or rows[0] != ["format", "inkling-logits-topk-v1"]:
        raise ValueError("unsupported logits fixture format")
    if (
        len(rows) < 4
        or rows[1] != ["prompt", expected_prompt]
        or rows[2] != ["adapter", adapter_label]
    ):
        raise ValueError("prompt or adapter identity differs from pinned fixture contract")
    try:
        prompt_count = int(rows[3][1])
    except (IndexError, ValueError) as exc:
        raise ValueError("missing prompt token count") from exc
    token_rows = [row for row in rows if row and row[0] == "prompt_token"]
    found_ids = [int(row[2]) for row in token_rows if len(row) == 3]
    if prompt_count != len(expected_ids) or found_ids != expected_ids:
        raise ValueError("fixture prompt token IDs differ from tokenizer fixture")
    positions = {int(row[1]) for row in rows if row and row[0] == "logit" and len(row) == 5}
    for position in positions:
        logits = [
            row
            for row in rows
            if row and row[0] == "logit" and len(row) == 5 and int(row[1]) == position
        ]
        greedy = [
            row
            for row in rows
            if row and row[0] == "greedy_token" and len(row) == 3 and int(row[1]) == position
        ]
        if len(logits) != 16 or len(greedy) != 1:
            raise ValueError(f"position {position} must contain 16 logits and one greedy token")
        ranked = sorted(logits, key=lambda row: int(row[2]))
        if [int(row[2]) for row in ranked] != list(range(16)):
            raise ValueError(f"position {position} top-k rank sequence is incomplete")
        greedy_id = int(greedy[0][2])
        if greedy_id != int(logits[0][3]):
            raise ValueError(f"position {position} greedy token differs from top-ranked token")
    if positions != {0, 1, 2}:
        raise ValueError("fixture must contain prompt plus two decode-position top-k records")
    return {"prompt_token_count": prompt_count, "positions": sorted(positions), "top_k": 16}


def validate_fixture(
    manifest: dict,
    model_manifest: dict,
    tokenizer_contract: dict,
    base_tsv: bytes,
    adapter_tsv: bytes,
) -> dict:
    source = manifest.get("runtime", {})
    model = manifest.get("model", {})
    adapter = manifest.get("adapter", {})
    candidate = next(
        (
            item
            for item in model_manifest.get("gguf_candidates", [])
            if item.get("file") == model.get("file")
        ),
        None,
    )
    pinned_adapter = model_manifest.get("pi_gguf", {})
    input_record = manifest.get("input", {})
    expected_ids = tokenizer_contract.get("tokenizer", {}).get("fixture_token_ids")
    prompt = tokenizer_contract.get("tokenizer", {}).get("fixture_prompt_utf8")
    if (
        source.get("commit") != LLAMA_COMMIT
        or source.get("backend") != "CPU only; n_gpu_layers=0"
        or manifest.get("host", {}).get("cpu") != "Intel Xeon X5675, 1 socket, 6 cores / 12 threads"
    ):
        raise ValueError("reference runtime is not the pinned CPU-only T5500 run")
    if (
        candidate is None
        or model.get("repository") != candidate.get("repository")
        or model.get("revision") != candidate.get("revision")
        or model.get("sha256") != candidate.get("sha256")
    ):
        raise ValueError("reference base model identity differs from project manifest")
    if (
        adapter.get("repository") != pinned_adapter.get("repository")
        or adapter.get("revision") != pinned_adapter.get("revision")
        or adapter.get("file") != pinned_adapter.get("lora_file", {}).get("name")
        or adapter.get("sha256") != pinned_adapter.get("lora_file", {}).get("sha256")
        or adapter.get("scale") != 1.0
    ):
        raise ValueError("reference adapter identity differs from project manifest")
    if (
        input_record.get("prompt_utf8") != prompt
        or input_record.get("token_ids") != expected_ids
        or input_record.get("generated_token_ids_base")
        != input_record.get("generated_token_ids_adapter")
    ):
        raise ValueError("reference input tokenization differs from pinned tokenizer contract")
    if digest(base_tsv) != manifest.get("outputs", {}).get("base_topk_sha256") or digest(
        adapter_tsv
    ) != manifest.get("outputs", {}).get("adapter_topk_sha256"):
        raise ValueError("logits TSV hash differs from fixture manifest")
    base = inspect_tsv(base_tsv, "none", prompt, expected_ids)
    adapter_result = inspect_tsv(adapter_tsv, adapter["file"], prompt, expected_ids)
    return {
        "schema": "llm.asm.inkling-reference-fixture-validation",
        "schema_version": 1,
        "model_file": model["file"],
        "model_sha256": model["sha256"],
        "adapter_file": adapter["file"],
        "adapter_sha256": adapter["sha256"],
        "base_topk_sha256": digest(base_tsv),
        "adapter_topk_sha256": digest(adapter_tsv),
        "base_fixture": base,
        "adapter_fixture": adapter_result,
        "reference_only": True,
        "llm_asm_inference_performed": False,
        "quality_evaluated": False,
        "gpu_execution": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "fixture_manifest",
        "model_manifest",
        "tokenizer_contract",
        "base_tsv",
        "adapter_tsv",
        "out",
    ):
        parser.add_argument(f"--{name.replace('_', '-')}", dest=name, type=Path, required=True)
    args = parser.parse_args()
    result = validate_fixture(
        json.loads(args.fixture_manifest.read_text()),
        json.loads(args.model_manifest.read_text()),
        json.loads(args.tokenizer_contract.read_text()),
        args.base_tsv.read_bytes(),
        args.adapter_tsv.read_bytes(),
    )
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        "PASS: pinned upstream base/adapter fixtures match their manifests; llm.asm inference remains untested"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
