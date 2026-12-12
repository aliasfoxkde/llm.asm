#!/usr/bin/env python3
"""Compare pinned PEFT and vLLM adapter exports tensor by tensor (no inference)."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path


PEFT_TO_VLLM = {"q_proj": "wq_du", "k_proj": "wk_dv", "v_proj": "wv_dv", "o_proj": "wo_ud"}
PEFT_NAME = re.compile(
    r"^base_model\.model\.model\.language_model\.layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.linear\.lora_([AB])\.weight$"
)
VLLM_NAME = re.compile(
    r"^base_model\.model\.model\.llm\.layers\.(\d+)\.attn\.(wq_du|wk_dv|wv_dv|wo_ud)\.lora_([AB])\.weight$"
)


def sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def parse_safetensors(raw: bytes):
    if len(raw) < 8:
        raise ValueError("truncated safetensors prefix")
    header_len = int.from_bytes(raw[:8], "little")
    header_end = 8 + header_len
    if header_end > len(raw):
        raise ValueError("truncated safetensors header")
    header = json.loads(raw[8:header_end])
    tensors = {name: item for name, item in header.items() if name != "__metadata__"}
    spans = sorted(
        (item["data_offsets"][0], item["data_offsets"][1], name) for name, item in tensors.items()
    )
    cursor = 0
    for start, end, name in spans:
        if start != cursor or end <= start:
            raise ValueError(f"invalid or overlapping safetensors range: {name}")
        cursor = end
    if header_end + cursor != len(raw):
        raise ValueError("safetensors header and payload length do not equal file size")
    return tensors, header_end


def compare_exports(peft_raw: bytes, vllm_raw: bytes, manifest: dict) -> dict:
    adapter = manifest["pi_adapter"]
    expected = {
        "peft": (adapter["source_weight_file"]["bytes"], adapter["source_weight_file"]["sha256"]),
        "vllm": (adapter["vllm_weight_file"]["bytes"], adapter["vllm_weight_file"]["sha256"]),
    }
    actual = {"peft": (len(peft_raw), sha256(peft_raw)), "vllm": (len(vllm_raw), sha256(vllm_raw))}
    for kind in expected:
        if actual[kind] != expected[kind]:
            raise ValueError(f"{kind} adapter file size or SHA256 differs from pinned manifest")
    peft, peft_offset = parse_safetensors(peft_raw)
    vllm, vllm_offset = parse_safetensors(vllm_raw)
    if len(peft) != 192 or len(vllm) != 192:
        raise ValueError("both adapter exports must contain all 192 tensors")
    peft_index = {}
    for name, item in peft.items():
        match = PEFT_NAME.fullmatch(name)
        if not match:
            raise ValueError(f"unrecognized PEFT tensor name: {name}")
        layer, module, factor = int(match.group(1)), match.group(2), match.group(3)
        key = (layer, module, factor)
        if key in peft_index:
            raise ValueError(f"duplicate PEFT tensor identity: {key}")
        peft_index[key] = (name, item)
    vllm_index = {}
    reverse = {value: key for key, value in PEFT_TO_VLLM.items()}
    for name, item in vllm.items():
        match = VLLM_NAME.fullmatch(name)
        if not match:
            raise ValueError(f"unrecognized vLLM tensor name: {name}")
        layer, module, factor = int(match.group(1)), reverse[match.group(2)], match.group(3)
        key = (layer, module, factor)
        if key in vllm_index:
            raise ValueError(f"duplicate vLLM tensor identity: {key}")
        vllm_index[key] = (name, item)
    if peft_index.keys() != vllm_index.keys() or len(peft_index) != 192:
        raise ValueError("PEFT and vLLM tensor identities do not have complete one-to-one coverage")
    pair_hashes = {}
    name_pairs = {}
    for key, (peft_name, peft_item) in peft_index.items():
        vllm_name, vllm_item = vllm_index[key]
        if peft_item["dtype"] != vllm_item["dtype"] or peft_item["shape"] != vllm_item["shape"]:
            raise ValueError(f"PEFT/vLLM tensor metadata mismatch: {peft_name} / {vllm_name}")
        p0, p1 = peft_item["data_offsets"]
        v0, v1 = vllm_item["data_offsets"]
        pbytes = peft_raw[peft_offset + p0 : peft_offset + p1]
        vbytes = vllm_raw[vllm_offset + v0 : vllm_offset + v1]
        if pbytes != vbytes:
            raise ValueError(f"PEFT/vLLM tensor payload differs: {peft_name} / {vllm_name}")
        pair_hashes[f"{key[0]}:{key[1]}:{key[2]}"] = sha256(pbytes)
        name_pairs[peft_name] = vllm_name
    return {
        "schema": "llm.asm.inkling-adapter-export-parity",
        "schema_version": 1,
        "peft_file_bytes": len(peft_raw),
        "peft_file_sha256": actual["peft"][1],
        "vllm_file_bytes": len(vllm_raw),
        "vllm_file_sha256": actual["vllm"][1],
        "tensor_pairs_compared": len(pair_hashes),
        "peft_to_vllm_module_mapping": PEFT_TO_VLLM,
        "tensor_metadata_and_payloads_identical": True,
        "tensor_name_pairs": dict(sorted(name_pairs.items())),
        "tensor_payload_sha256": pair_hashes,
        "model_loaded": False,
        "adapter_applied": False,
        "inference_performed": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--peft-adapter", type=Path, required=True)
    parser.add_argument("--vllm-adapter", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = compare_exports(
        args.peft_adapter.read_bytes(),
        args.vllm_adapter.read_bytes(),
        json.loads(args.manifest.read_text()),
    )
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"PASS: compared {result['tensor_pairs_compared']} PEFT/vLLM payload pairs; no inference performed"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
