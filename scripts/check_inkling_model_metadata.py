#!/usr/bin/env python3
"""Validate pinned Inkling GGUF architecture metadata against its model manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path


def _expect(actual: dict, key: str, expected) -> None:
    if key not in actual:
        raise ValueError(f"required GGUF metadata is missing: {key}")
    value = actual[key]
    if isinstance(expected, float):
        if not isinstance(value, (int, float)) or not math.isclose(
            value, expected, rel_tol=1e-7, abs_tol=1e-7
        ):
            raise ValueError(f"GGUF metadata mismatch for {key}: {value!r} != {expected!r}")
    elif value != expected:
        raise ValueError(f"GGUF metadata mismatch for {key}: {value!r} != {expected!r}")


def _routing_scale(routing: str) -> float:
    match = re.search(r"routing scale ([0-9.]+)", routing)
    if not match:
        raise ValueError("model manifest routing scale is missing")
    return float(match.group(1))


def validate(inventory: dict, manifest: dict, inventory_path: str, inventory_sha256: str) -> dict:
    model = manifest.get("base_model", {})
    cfg = model.get("config", {})
    if "inkling2_loop" not in model.get("architecture", ""):
        raise ValueError("model manifest architecture must be inkling2_loop")
    candidate = next(
        (
            item
            for item in manifest.get("gguf_candidates", [])
            if item.get("file") == inventory.get("file")
        ),
        None,
    )
    if candidate is None:
        raise ValueError("GGUF inventory is not a pinned model candidate")
    if inventory.get("file_size") != candidate.get("bytes"):
        raise ValueError("GGUF inventory size does not match pinned candidate")
    recorded_hash = inventory.get("artifact_sha256_pinned_not_recomputed", inventory.get("sha256"))
    if recorded_hash is not None and recorded_hash != candidate.get("sha256"):
        raise ValueError("GGUF inventory hash does not match pinned candidate")
    if inventory.get("architecture") != "inkling2_loop":
        raise ValueError("header inventory architecture is not inkling2_loop")
    if inventory.get("tensor_count") != 704:
        raise ValueError("pinned Inkling tensor inventory must contain 704 records")

    layers = int(cfg["layers"])
    heads = int(cfg["attention_heads"])
    kv_heads = int(cfg["kv_heads"])
    if (
        cfg["attention_pattern"]
        != "five local layers followed by one full attention layer, repeated four times"
    ):
        raise ValueError("unsupported attention pattern description")
    pattern = ([True] * 5 + [False]) * (layers // 6)
    if len(pattern) != layers:
        raise ValueError("layer count is not aligned to six-layer attention pattern")
    metadata_expectations = {
        "general.architecture": "inkling2_loop",
        "inkling2_loop.block_count": layers,
        "inkling2_loop.context_length": cfg["max_context"],
        "inkling2_loop.embedding_length": cfg["hidden_size"],
        "inkling2_loop.feed_forward_length": cfg["intermediate_size"],
        "inkling2_loop.attention.head_count": [heads] * layers,
        "inkling2_loop.attention.head_count_kv": [kv_heads] * layers,
        "inkling2_loop.attention.key_length": cfg["head_dimension"],
        "inkling2_loop.attention.value_length": cfg["head_dimension"],
        "inkling2_loop.attention.key_length_swa": cfg["head_dimension"],
        "inkling2_loop.attention.value_length_swa": cfg["head_dimension"],
        "inkling2_loop.attention.sliding_window": cfg["local_attention_window"],
        "inkling2_loop.attention.sliding_window_pattern": pattern,
        "inkling2_loop.expert_count": cfg["experts"],
        "inkling2_loop.expert_used_count": cfg["experts_per_token"],
        "inkling2_loop.expert_weights_scale": _routing_scale(cfg["routing"]),
        "inkling2_loop.vocab_size": cfg["vocab_size"],
        "inkling2_loop.vocab_size_unpadded": cfg["unpadded_vocab_size"],
        "inkling2_loop.final_logit_softcapping": float(cfg["output_logit_soft_cap"]),
        "inkling2_loop.loop.start": cfg["loop_start_layer"],
        "inkling2_loop.loop.end": cfg["loop_end_layer"],
        "inkling2_loop.loop.count": cfg["loop_passes"],
        "inkling2_loop.loop.gate_rank": 64,
        "inkling2_loop.loop.varying": False,
    }
    header = inventory.get("metadata", {})
    for key, expected in metadata_expectations.items():
        _expect(header, key, expected)

    tokenizer = model.get("tokenizer", {})
    template = model.get("chat_template", {})
    for label, pinned in (("tokenizer", tokenizer), ("chat_template", template)):
        if not all(
            pinned.get(key) for key in ("repository", "repository_revision", "file", "sha256")
        ):
            raise ValueError(f"pinned {label} identity is incomplete")
        if (
            not re.fullmatch(r"[0-9a-f]{40}", pinned["repository_revision"])
            or not re.fullmatch(r"[0-9a-f]{64}", pinned["sha256"])
            or not isinstance(pinned.get("bytes"), int)
            or pinned["bytes"] <= 0
        ):
            raise ValueError(f"pinned {label} revision/hash/size is invalid")
    if tokenizer["repository_revision"] != model.get("revision") or template[
        "repository_revision"
    ] != model.get("revision"):
        raise ValueError("tokenizer/template revisions do not match the pinned model revision")
    if cfg.get("shared_experts") != 0 or "sigmoid top-8" not in cfg.get("routing", ""):
        raise ValueError("model config is outside the pinned Inkling routing contract")
    return {
        "schema": "llm.asm.inkling-metadata-validation",
        "schema_version": 1,
        "architecture": "inkling2_loop",
        "model_revision": model["revision"],
        "gguf_file": candidate["file"],
        "gguf_sha256_pinned_not_recomputed": candidate["sha256"],
        "manifest_tokenizer_sha256": tokenizer["sha256"],
        "manifest_chat_template_sha256": template["sha256"],
        "source_inventory": inventory_path,
        "source_inventory_sha256": inventory_sha256,
        "validated_metadata_keys": sorted(metadata_expectations),
        "validated_tensor_count": inventory.get("tensor_count"),
        "runtime_executable": False,
    }


def load_and_validate(inventory_path: Path, manifest_path: Path) -> dict:
    raw = inventory_path.read_bytes()
    return validate(
        json.loads(raw),
        json.loads(manifest_path.read_text()),
        inventory_path.name,
        hashlib.sha256(raw).hexdigest(),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("model_manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = load_and_validate(args.inventory, args.model_manifest)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"PASS: {len(result['validated_metadata_keys'])} metadata keys match pinned Inkling config; runtime remains unsupported"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
