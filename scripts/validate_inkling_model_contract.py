#!/usr/bin/env python3
"""Join pinned Inkling metadata evidence into a non-executable model contract."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


MODEL_REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
GGUF_REVISION = "f0da1097633dd7c2f5733e4077cff861be122245"
ADAPTER_REVISION = "4e7750385d9ca0354f6dcdfb0cd58e1ffb30e68c"
IQ3S_INVENTORY_SHA256 = "30a32f0c1dba89ec8def19c18de167cfaf08bc16a8a7e18b19460750b74ade39"


def sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def build_contract(
    manifest: dict,
    inventory: dict,
    inventory_raw: bytes,
    sidecar: dict,
    sidecar_validation: dict,
    input_contract: dict,
    preflight: dict,
    adapter_validation: dict,
    adapter_parity: dict,
) -> dict:
    model = manifest.get("base_model", {})
    candidate = next(
        (
            item
            for item in manifest.get("gguf_candidates", [])
            if item.get("file") == "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"
        ),
        None,
    )
    if (
        model.get("revision") != MODEL_REVISION
        or candidate is None
        or candidate.get("revision") != GGUF_REVISION
        or inventory.get("schema") != "llm.asm.inkling-tensor-role-map"
        or inventory.get("architecture") != "inkling2_loop"
        or inventory.get("source_tensor_count") != 704
        or len(inventory.get("mappings", [])) != 704
        or inventory.get("source_inventory") != "2026-12-04-t5500-inkling-iq3s-runtime-tensors.json"
    ):
        raise ValueError("base model and complete GGUF inventory are not pinned Inkling evidence")
    role_map_hash = sha256(inventory_raw)
    inv_hash = inventory.get("source_inventory_sha256")
    if inv_hash != IQ3S_INVENTORY_SHA256:
        raise ValueError("role map does not identify a pinned source-inventory hash")
    sidecar_hash = sha256(json.dumps(sidecar, sort_keys=True, separators=(",", ":")).encode())
    if (
        sidecar.get("format") != "llm.asm.inkling-sidecar"
        or sidecar.get("version") != 1
        or sidecar.get("source", {}).get("inventory_sha256") != inv_hash
        or len(sidecar.get("tensors", [])) != 704
        or sidecar.get("execution")
        != {
            "executable": False,
            "payload_transformed": False,
            "runtime_family_status": "unsupported",
        }
    ):
        raise ValueError("serialized sidecar is inconsistent or claims execution")
    if (
        sidecar_validation.get("schema") != "llm.asm.inkling-sidecar-validation"
        or sidecar_validation.get("source_inventory_sha256") != inv_hash
        or sidecar_validation.get("sidecar_sha256") != sidecar_hash
        or sidecar_validation.get("tensor_count") != 704
        or sidecar_validation.get("source_identity_match") is not True
        or sidecar_validation.get("all_tensor_records_match") is not True
        or sidecar_validation.get("ranges_valid_and_non_overlapping") is not True
        or sidecar_validation.get("runtime_executable") is not False
        or sidecar_validation.get("payload_transformed") is not False
    ):
        raise ValueError("sidecar validation is missing, inconsistent, or not fail-closed")
    if (
        input_contract.get("schema") != "llm.asm.inkling-model-input-contract"
        or input_contract.get("architecture") != "inkling2_loop"
        or input_contract.get("model_revision") != MODEL_REVISION
        or input_contract.get("source_gguf") != candidate["file"]
        or input_contract.get("source_gguf_sha256") != candidate["sha256"]
        or input_contract.get("runtime_executable") is not False
    ):
        raise ValueError("tokenizer/model input contract does not match pinned base model")
    if (
        preflight.get("schema") != "llm.asm.inkling-converter-input-preflight"
        or preflight.get("preflight_passed") is not True
        or preflight.get("source_inventory_sha256") != inv_hash
        or preflight.get("source_gguf") != candidate["file"]
        or preflight.get("source_gguf_sha256_pinned") != candidate["sha256"]
        or preflight.get("template_render_verified") is not True
        or preflight.get("conversion_allowed") is not False
        or preflight.get("runtime_executable") is not False
    ):
        raise ValueError("joined tokenizer/template/stop-token preflight is absent or inconsistent")

    adapter = manifest.get("pi_adapter", {})
    if (
        adapter.get("revision") != ADAPTER_REVISION
        or adapter_validation.get("schema") != "llm.asm.inkling-adapter-metadata-validation"
        or adapter_validation.get("adapter_revision") != ADAPTER_REVISION
        or adapter_validation.get("base_model_repository") != model.get("repository")
        or adapter_validation.get("base_model_revision_in_adapter_config") is not None
        or adapter_validation.get("tensor_count") != 192
        or adapter_validation.get("runtime_executable") is not False
        or adapter_validation.get("adapter_application_verified") is not False
    ):
        raise ValueError("adapter metadata does not match the pinned base/adapter contract")
    if (
        adapter_parity.get("schema") != "llm.asm.inkling-adapter-export-parity"
        or adapter_parity.get("tensor_pairs_compared") != 192
        or adapter_parity.get("tensor_metadata_and_payloads_identical") is not True
        or adapter_parity.get("model_loaded") is not False
        or adapter_parity.get("adapter_applied") is not False
        or adapter_parity.get("inference_performed") is not False
    ):
        raise ValueError("adapter export parity evidence is incomplete or implies execution")

    return {
        "schema": "llm.asm.inkling-model-contract-validation",
        "schema_version": 1,
        "architecture": "inkling2_loop",
        "model_revision": MODEL_REVISION,
        "gguf_revision": GGUF_REVISION,
        "source_gguf": candidate["file"],
        "source_gguf_sha256_pinned": candidate["sha256"],
        "source_inventory_sha256": inv_hash,
        "role_map_sha256": role_map_hash,
        "sidecar_sha256": sidecar_hash,
        "tokenizer_contract_sha256": input_contract.get("tokenizer", {}).get("sha256"),
        "chat_template_contract_sha256": input_contract.get("chat_template", {}).get("sha256"),
        "tensor_count": 704,
        "adapter_revision": ADAPTER_REVISION,
        "adapter_tensor_pairs_payload_equal": 192,
        "adapter_training_base_revision_pinned": False,
        "adapter_applied": False,
        "contract_validated": True,
        "metadata_only": True,
        "conversion_allowed": False,
        "runtime_executable": False,
        "inference_performed": False,
        "limitations": [
            "adapter config and released training recipe do not pin the exact resolved base revision",
            "tensor metadata parity does not establish adapter application or model quality",
            "the joined contract does not provide an Inkling runtime",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "manifest",
        "inventory",
        "sidecar",
        "sidecar_validation",
        "input_contract",
        "preflight",
        "adapter_validation",
        "adapter_parity",
        "out",
    ):
        parser.add_argument(f"--{name.replace('_', '-')}", dest=name, type=Path, required=True)
    args = parser.parse_args()
    raw = args.inventory.read_bytes()
    result = build_contract(
        json.loads(args.manifest.read_text()),
        json.loads(raw),
        raw,
        json.loads(args.sidecar.read_text()),
        json.loads(args.sidecar_validation.read_text()),
        json.loads(args.input_contract.read_text()),
        json.loads(args.preflight.read_text()),
        json.loads(args.adapter_validation.read_text()),
        json.loads(args.adapter_parity.read_text()),
    )
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS: pinned Inkling metadata contract joined; conversion and execution remain disabled")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
