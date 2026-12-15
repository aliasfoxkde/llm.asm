#!/usr/bin/env python3
"""Check that the pinned vLLM adapter config names match its tensor inventory."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

ADAPTER_REVISION = "4e7750385d9ca0354f6dcdfb0cd58e1ffb30e68c"


def sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def validate_names(
    root_config: dict, vllm_config: dict, vllm_raw: bytes, inventory: dict, inventory_raw: bytes
) -> dict:
    if inventory.get("revision") != ADAPTER_REVISION or ADAPTER_REVISION not in inventory.get(
        "source_url", ""
    ):
        raise ValueError("tensor inventory does not identify the pinned adapter revision")
    if vllm_config.get("base_model_name_or_path") != root_config.get("base_model_name_or_path"):
        raise ValueError("PEFT and vLLM configs identify different base models")
    for key in ("r", "lora_alpha", "task_type", "bias", "use_dora"):
        if vllm_config.get(key) != root_config.get(key):
            raise ValueError(f"PEFT and vLLM config mismatch for {key}")
    targets = vllm_config.get("target_modules")
    if not isinstance(targets, list) or not targets or any(not isinstance(x, str) for x in targets):
        raise ValueError("vLLM target module list is missing")
    observed = set()
    pattern = re.compile(
        r"^base_model\.model\.model\.llm\.layers\.\d+\.attn\.([a-z_]+)\.lora_[AB]\.weight$"
    )
    family_counts = {}  # type: ignore[var-annotated]
    for name in inventory.get("tensors", {}):
        match = pattern.fullmatch(name)
        if not match:
            raise ValueError(f"unrecognized vLLM tensor name: {name}")
        family = match.group(1)
        observed.add(family)
        family_counts[family] = family_counts.get(family, 0) + 1
    if set(targets) != observed:
        raise ValueError("vLLM target module list differs from inventoried tensor families")
    if len(inventory.get("tensors", {})) != 192 or any(
        count != 48 for count in family_counts.values()
    ):
        raise ValueError("vLLM tensor family counts do not match 24 layers with A/B factors")
    if vllm_config.get("revision") is not None:
        raise ValueError("vLLM config unexpectedly pins a different base revision")
    return {
        "schema": "llm.asm.inkling-vllm-adapter-name-validation",
        "schema_version": 1,
        "adapter_revision": ADAPTER_REVISION,
        "vllm_config_sha256": sha256(vllm_raw),
        "tensor_inventory_sha256": sha256(inventory_raw),
        "target_modules": sorted(targets),
        "inventory_tensor_families": sorted(observed),
        "tensor_count": len(inventory["tensors"]),
        "tensor_count_by_family": dict(sorted(family_counts.items())),
        "vllm_config_matches_inventory_names": True,
        "canonical_peft_target_crosswalk_verified": False,
        "base_model_revision_pinned": False,
        "runtime_executable": False,
        "adapter_application_verified": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root_config", "vllm_config", "inventory"):
        parser.add_argument(f"--{name.replace('_', '-')}", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raw = {
        key: getattr(args, key).read_bytes() for key in ("root_config", "vllm_config", "inventory")
    }
    result = validate_names(
        json.loads(raw["root_config"]),
        json.loads(raw["vllm_config"]),
        raw["vllm_config"],
        json.loads(raw["inventory"]),
        raw["inventory"],
    )
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS: vLLM target names exactly match all inventoried tensor families")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
