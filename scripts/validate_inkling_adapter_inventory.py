#!/usr/bin/env python3
"""Reconcile pinned Inkling Pi LoRA metadata with its vLLM tensor inventory."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path


ADAPTER_REVISION = "4e7750385d9ca0354f6dcdfb0cd58e1ffb30e68c"
BASE_REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
VLLM_MODULES = {"wk_dv", "wo_ud", "wq_du", "wv_dv"}
CANONICAL_TARGETS = {"q_proj", "k_proj", "v_proj", "o_proj"}


def sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def validate_adapter(
    manifest: dict, config: dict, config_raw: bytes, inventory: dict, inventory_raw: bytes
) -> dict:
    adapter = manifest.get("pi_adapter", {})
    if (
        adapter.get("revision") != ADAPTER_REVISION
        or adapter.get("repository") != "harness-hub/Inkling-2-Mini-pi-adapted"
    ):
        raise ValueError("manifest adapter identity is not pinned")
    if inventory.get("revision") != ADAPTER_REVISION or ADAPTER_REVISION not in inventory.get(
        "source_url", ""
    ):
        raise ValueError("tensor inventory is not from the pinned adapter revision")
    if (
        config.get("base_model_name_or_path") != adapter.get("base_model")
        or adapter.get("base_model") != "thinkingmachines/Inkling-2-Mini"
    ):
        raise ValueError("adapter base-model identity mismatch")
    if (
        config.get("peft_type") != "LORA"
        or config.get("r") != adapter.get("adapter_config", {}).get("rank")
        or config.get("lora_alpha") != adapter.get("adapter_config", {}).get("alpha")
        or config.get("task_type") != adapter.get("adapter_config", {}).get("task_type")
        or config.get("bias") != adapter.get("adapter_config", {}).get("bias")
        or config.get("use_dora") != adapter.get("adapter_config", {}).get("dora")
    ):
        raise ValueError("upstream PEFT config differs from manifest adapter settings")
    if config.get("revision") is not None:
        raise ValueError("adapter config now specifies an unexpected base revision")
    target_pattern = config.get("target_modules")
    if not isinstance(target_pattern, str):
        raise ValueError("upstream target module expression missing")
    targets = set(re.findall(r"(?:q_proj|k_proj|v_proj|o_proj)", target_pattern))
    if targets != CANONICAL_TARGETS or set(adapter["adapter_config"]["target_module_families"]) != {
        "q",
        "k",
        "v",
        "o",
    }:
        raise ValueError("adapter target families are incomplete or unexpected")

    if inventory.get("tensor_count") != 192 or len(inventory.get("tensors", {})) != 192:
        raise ValueError("complete 192-tensor vLLM inventory required")
    if inventory.get("header_bytes") != 27136:
        raise ValueError("unexpected vLLM safetensors header size")
    tensors = inventory["tensors"]
    parsed = {}
    pattern = re.compile(
        r"^base_model\.model\.model\.llm\.layers\.(\d+)\.attn\.([a-z_]+)\.lora_([AB])\.weight$"
    )
    for name, item in tensors.items():
        match = pattern.fullmatch(name)
        if not match:
            raise ValueError(f"unrecognized vLLM adapter tensor name: {name}")
        layer, module, factor = int(match.group(1)), match.group(2), match.group(3)
        if not 0 <= layer < 24 or module not in VLLM_MODULES or item.get("dtype") != "F32":
            raise ValueError(f"unexpected layer/module/dtype in adapter inventory: {name}")
        key = (layer, module, factor)
        if key in parsed:
            raise ValueError(f"duplicate adapter factor: {key}")
        parsed[key] = item
    if len(parsed) != 24 * 4 * 2 or set(layer for layer, _, _ in parsed) != set(range(24)):
        raise ValueError("adapter factors do not cover all 24 layers and four vLLM module families")
    rank = config["r"]
    for layer in range(24):
        for module in VLLM_MODULES:
            a = parsed[(layer, module, "A")]["shape"]
            b = parsed[(layer, module, "B")]["shape"]
            if len(a) != 2 or len(b) != 2 or a[0] != rank or b[1] != rank:
                raise ValueError(f"LoRA A/B factor rank mismatch at layer {layer}, {module}")

    offsets = sorted(
        (item["data_offsets"][0], item["data_offsets"][1], name) for name, item in tensors.items()
    )
    cursor = 0
    for start, end, name in offsets:
        if start != cursor or end <= start:
            raise ValueError(f"adapter payload range gap/overlap at {name}")
        cursor = end
    vllm_size = adapter["vllm_weight_file"]["bytes"]
    # Safetensors data offsets exclude the 8-byte little-endian header-length prefix.
    if cursor + inventory["header_bytes"] + 8 != vllm_size:
        raise ValueError("adapter inventory payload/header lengths do not match pinned file size")
    if adapter.get("vllm_tensor_inventory") != "2026-12-04-inkling-pi-vllm-adapter-tensors.json":
        raise ValueError("manifest points to an unexpected adapter tensor inventory")
    return {
        "schema": "llm.asm.inkling-adapter-metadata-validation",
        "schema_version": 1,
        "adapter_repository": adapter["repository"],
        "adapter_revision": ADAPTER_REVISION,
        "adapter_config_sha256": sha256(config_raw),
        "tensor_inventory_sha256": sha256(inventory_raw),
        "base_model_repository": adapter["base_model"],
        "base_model_revision_in_adapter_config": config.get("revision"),
        "rank": rank,
        "alpha": config["lora_alpha"],
        "canonical_target_modules": sorted(targets),
        "vllm_module_families_observed": sorted(VLLM_MODULES),
        "observed_factor_shapes_by_family": {
            module: {
                factor: sorted(
                    {tuple(parsed[(layer, module, factor)]["shape"]) for layer in range(24)}
                )
                for factor in ("A", "B")
            }
            for module in sorted(VLLM_MODULES)
        },
        "tensor_count": len(tensors),
        "layers_covered": 24,
        "factors_per_layer_module": ["A", "B"],
        "tensor_dtype": "F32",
        "vllm_file_size_matches_payload_and_header": True,
        "vllm_name_to_canonical_target_crosswalk_verified": False,
        "runtime_executable": False,
        "adapter_application_verified": False,
        "limitations": [
            "PEFT adapter config has no pinned base-model revision (revision is null)",
            "vLLM tensor-family names and fused dimensions are not proven to map one-to-one to canonical PEFT target matrices",
            "adapter and base checkpoint weights are not locally installed; file hashes remain manifest pins",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config_raw, inventory_raw = args.config.read_bytes(), args.inventory.read_bytes()
    result = validate_adapter(
        json.loads(args.manifest.read_text()),
        json.loads(config_raw),
        config_raw,
        json.loads(inventory_raw),
        inventory_raw,
    )
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"PASS: reconciled adapter config and {result['tensor_count']} tensor records; runtime remains disabled"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
