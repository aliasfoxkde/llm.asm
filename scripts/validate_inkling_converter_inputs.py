#!/usr/bin/env python3
"""Fail-closed offline preflight for the pinned Inkling converter inputs.

This validates evidence consistency only. Conversion and inference are always disabled.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
SUPPORTED_READER_TYPES = {0, 8, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 30, 42}
UNSUPPORTED_RUNTIME_FAMILIES = {
    "inkling2_loop_attention_and_relative_bias",
    "recurrent_convolution_state_execution",
    "cross_pass_message_controller_execution",
    "sigmoid_top8_moe_execution",
    "inkling_quantized_tensor_decoding",
    "inkling_tokenizer_chat_template_and_adapter_execution",
}


def sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def build_preflight(
    manifest: dict,
    inventory: dict,
    inventory_sha: str,
    role_map: dict,
    metadata_report: dict,
    input_contract: dict,
    template_render: dict,
    stop_validation: dict,
    input_hashes=None,
) -> dict:
    model = manifest.get("base_model", {})
    if "inkling2_loop" not in model.get("architecture", "") or model.get("revision") != REVISION:
        raise ValueError("manifest is not the pinned Inkling2Loop model")
    if inventory.get("architecture") != "inkling2_loop" or inventory.get("tensor_count") != 704:
        raise ValueError("source inventory must contain all 704 Inkling tensor records")
    candidate = next(
        (x for x in manifest.get("gguf_candidates", []) if x.get("file") == inventory.get("file")),
        None,
    )
    if candidate is None or candidate.get("revision") != "f0da1097633dd7c2f5733e4077cff861be122245":
        raise ValueError("source inventory is not a pinned GGUF candidate")
    if (
        role_map.get("schema") != "llm.asm.inkling-tensor-role-map"
        or role_map.get("runtime_executable") is not False
    ):
        raise ValueError("complete non-executable tensor role map required")
    if role_map.get("source_inventory_sha256") != inventory_sha:
        raise ValueError("role map does not hash this source inventory")
    if (
        role_map.get("source_tensor_count") != 704
        or role_map.get("layer_tensor_count") != 699
        or role_map.get("global_tensor_count") != 5
    ):
        raise ValueError("role map must retain the complete 699-layer / 5-global source mapping")
    source_tensors = inventory.get("tensors", [])
    mapped = role_map.get("mappings", [])
    source_by_name = {item.get("name"): item for item in source_tensors}
    role_by_name = {item.get("name"): item for item in mapped}
    if (
        len(source_by_name) != 704
        or len(role_by_name) != 704
        or source_by_name.keys() != role_by_name.keys()
    ):
        raise ValueError("source tensors and role-map coverage differ")
    for name, record in source_by_name.items():
        mapped_record = role_by_name[name]
        if mapped_record.get("runtime_supported") is not False:
            raise ValueError(f"runtime-enabled role is forbidden: {name}")
        for field in (
            "shape",
            "dimensions",
            "type_id",
            "type_name",
            "offset",
            "data_offset_relative",
            "byte_size",
        ):
            if mapped_record.get(field) != record.get(field):
                raise ValueError(f"source role metadata differs for {name}: {field}")
    type_ids = sorted({record["type_id"] for record in source_tensors})
    if not set(type_ids) <= SUPPORTED_READER_TYPES:
        raise ValueError("GGUF contains an unimplemented reader tensor type")

    metadata_items = metadata_report.get("artifacts", [])
    metadata_by_file = {item.get("gguf_file"): item for item in metadata_items}
    for item in manifest.get("gguf_candidates", []):
        if item.get("file") not in metadata_by_file:
            continue
        result = metadata_by_file[item["file"]]
        if (
            result.get("runtime_executable") is not False
            or result.get("architecture") != "inkling2_loop"
            or result.get("model_revision") != REVISION
            or result.get("gguf_sha256_pinned_not_recomputed") != item.get("sha256")
        ):
            raise ValueError("two-variant architecture metadata evidence mismatch")
    if len(metadata_by_file) != 2:
        raise ValueError("both pinned IQ3_S and IQ3_XXS metadata checks are required")

    if (
        input_contract.get("schema") != "llm.asm.inkling-model-input-contract"
        or input_contract.get("runtime_executable") is not False
        or input_contract.get("architecture") != "inkling2_loop"
        or input_contract.get("model_revision") != REVISION
        or input_contract.get("source_gguf") != candidate["file"]
        or input_contract.get("source_gguf_sha256") != candidate["sha256"]
        or set(input_contract.get("unimplemented_features", [])) != UNSUPPORTED_RUNTIME_FAMILIES
    ):
        raise ValueError("model input contract is not bound to the source inventory")
    if (
        template_render.get("schema") != "llm.asm.inkling-chat-template-render"
        or template_render.get("runtime_executable") is not False
        or template_render.get("model_inference_performed") is not False
        or template_render.get("model_revision") != REVISION
        or template_render.get("tokenizer_sha256") != model["tokenizer"]["sha256"]
        or template_render.get("chat_template_sha256") != model["chat_template"]["sha256"]
        or template_render.get("transformers_ids_match_direct_encoding") is not True
    ):
        raise ValueError("rendered-template evidence is absent, unpinned, or executable")
    stops = stop_validation.get("artifacts", [])
    stops_by_file = {item.get("artifact"): item for item in stops}
    for item in manifest.get("gguf_candidates", []):
        if item.get("file") not in stops_by_file:
            continue
        result = stops_by_file[item["file"]]
        if (
            result.get("runtime_executable") is not False
            or result.get("artifact_sha256_pinned") != item.get("sha256")
            or result.get("eos", {}).get("id") != result.get("eot", {}).get("id")
            or result.get("message_end", {}).get("id") == result.get("eos", {}).get("id")
        ):
            raise ValueError("stop-token evidence mismatch")
    if len(stops_by_file) != 2:
        raise ValueError("both pinned artifact stop-token checks are required")

    return {
        "schema": "llm.asm.inkling-converter-input-preflight",
        "schema_version": 1,
        "architecture": "inkling2_loop",
        "model_revision": REVISION,
        "source_gguf": candidate["file"],
        "source_gguf_sha256_pinned": candidate["sha256"],
        "source_inventory_sha256": inventory_sha,
        "input_evidence_sha256": input_hashes or {},
        "tensor_count": len(source_tensors),
        "layer_tensor_count": role_map.get("layer_tensor_count"),
        "global_tensor_count": role_map.get("global_tensor_count"),
        "reader_type_ids_present": type_ids,
        "metadata_variants_checked": sorted(metadata_by_file),
        "stop_token_variants_checked": sorted(stops_by_file),
        "template_render_verified": True,
        "preflight_passed": True,
        "conversion_allowed": False,
        "runtime_executable": False,
        "blocked_runtime_families": sorted(UNSUPPORTED_RUNTIME_FAMILIES),
        "reason_conversion_disabled": "architecture-specific graph, state, tokenizer, quantized-weight, and adapter execution are not implemented",
    }


def load_json(path: Path):
    return json.loads(path.read_text())


def load_and_validate(args) -> dict:
    inventory_raw = args.inventory.read_bytes()
    paths = {
        name: getattr(args, name)
        for name in (
            "model_manifest",
            "inventory",
            "role_map",
            "metadata_validation",
            "input_contract",
            "template_render",
            "stop_token_validation",
        )
    }
    input_hashes = {name: sha256(path.read_bytes()) for name, path in paths.items()}
    result = build_preflight(
        load_json(args.model_manifest),
        json.loads(inventory_raw),
        sha256(inventory_raw),
        load_json(args.role_map),
        load_json(args.metadata_validation),
        load_json(args.input_contract),
        load_json(args.template_render),
        load_json(args.stop_token_validation),
        input_hashes,
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "model_manifest",
        "inventory",
        "role_map",
        "metadata_validation",
        "input_contract",
        "template_render",
        "stop_token_validation",
    ):
        parser.add_argument(f"--{name.replace('_', '-')}", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = load_and_validate(args)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"PASS: {result['tensor_count']} records preflighted; conversion remains disabled")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
