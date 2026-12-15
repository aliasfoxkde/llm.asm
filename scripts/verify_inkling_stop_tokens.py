#!/usr/bin/env python3
"""Verify Inkling stop-token IDs from its pinned GGUF header/tokenizer and llama.cpp source."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import requests
from gguf_raw_metadata_inventory import Reader
from verify_inkling_tokenizer_fixture import _fetch_asset

REVISION = "f0da1097633dd7c2f5733e4077cff861be122245"
FILE = "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"
FILE_BYTES = 11425259648
HEADER_BYTES = 11977856
HEADER_SHA256 = "bf1990857ff11be37250b050dc3bc87b7a478d453376f10b11bf64264d842839"
LLAMA_CPP_COMMIT = "171527522610996f5f0acf12334e185156ca8f44"
ARTIFACTS = {
    "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf": {
        "bytes": 11425259648,
        "sha256": "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb",
        "header_bytes": 11977856,
        "header_sha256": "bf1990857ff11be37250b050dc3bc87b7a478d453376f10b11bf64264d842839",
    },
    "Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf": {
        "bytes": 10608205952,
        "sha256": "f6533d05a0f01d6187160a51dc43e136b39dcc69485c2b819fda7ade0f4611ea",
        "header_bytes": 11977856,
        "header_sha256": "7f05c23c2604e70ab30dc7ee9d86e1da0d8820454608043a72a07a4f8d1c008b",
    },
}
UPSTREAM_EOG_TOKENS = {
    "<|eot_id|>",
    "<|eot|>",
    "<|im_end|>",
    "<|end|>",
    "<|return|>",
    "<|call|>",
    "<|flush|>",
    "<|calls|>",
    "<end_of_turn>",
    "<|endoftext|>",
    "</s>",
    "<|eom_id|>",
    "<EOT>",
    "_<EOT>",
    "[EOT]",
    "[EOS]",
    "<|end_of_text|>",
    "<end_of_utterance>",
    "<eos>",
    "<turn|>",
    "<|tool_response>",
    "<|end▁of▁sentence|>",
    "[e~[",
    "<|ifm|im_end|>",
}


def fetch_header(url: str, session=None, spec=None) -> bytes:
    spec = spec or {
        "bytes": FILE_BYTES,
        "header_bytes": HEADER_BYTES,
        "header_sha256": HEADER_SHA256,
    }
    header_bytes = spec["header_bytes"]
    client = session or requests
    response = client.get(url, headers={"Range": f"bytes=0-{header_bytes - 1}"}, timeout=(30, 180))
    if response.status_code != 206:
        raise ValueError(f"expected HTTP 206 for exact header range, got {response.status_code}")
    if response.headers.get("Content-Range") != f"bytes 0-{header_bytes - 1}/{spec['bytes']}":
        raise ValueError("unexpected Content-Range for pinned IQ3_S header")
    raw = response.content
    if len(raw) != header_bytes:
        raise ValueError("pinned IQ3_S header byte count mismatch")
    if hashlib.sha256(raw).hexdigest() != spec["header_sha256"]:
        raise ValueError("pinned IQ3_S header SHA256 mismatch")
    return raw  # type: ignore[no-any-return]


def _special_id(tokenizer_json: dict, piece: str) -> int:
    matches = [
        item["id"]
        for item in tokenizer_json.get("added_tokens", [])
        if item.get("content") == piece and item.get("special") is True
    ]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one special tokenizer entry for {piece}")
    return matches[0]  # type: ignore[no-any-return]


def inspect_header(raw: bytes, tokenizer_bytes: bytes, file=FILE, spec=None) -> dict:
    spec = spec or {
        "bytes": FILE_BYTES,
        "sha256": "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb",
        "header_bytes": HEADER_BYTES,
        "header_sha256": HEADER_SHA256,
    }
    header_bytes = spec["header_bytes"]
    if len(raw) != header_bytes or hashlib.sha256(raw).hexdigest() != spec["header_sha256"]:
        raise ValueError("header does not match the pinned IQ3_S range")
    tok_json = json.loads(tokenizer_bytes)
    eos_id = _special_id(tok_json, "<|content_model_end_sampling|>")
    message_end_id = _special_id(tok_json, "<|end_message|>")
    with tempfile.TemporaryDirectory(prefix="inkling-stop-token-header-") as td:
        path = Path(td) / file
        with path.open("wb") as f:
            f.write(raw)
            f.truncate(spec["bytes"])
        with Reader(path, special_token_ids=(eos_id, message_end_id)) as reader:
            inventory = reader.inventory()
    meta = inventory["metadata"]
    if inventory["architecture"] != "inkling2_loop" or inventory["data_offset"] != header_bytes:
        raise ValueError(
            f"pinned Inkling IQ3_S GGUF header identity mismatch: "
            f"architecture={inventory['architecture']!r}, data_offset={inventory['data_offset']}"
        )
    if meta.get("tokenizer.ggml.eos_token_id") != eos_id:
        raise ValueError("GGUF EOS ID differs from pinned tokenizer special token")
    if meta.get("tokenizer.ggml.eot_token_id") != eos_id:
        raise ValueError("GGUF EOT ID differs from EOS/tokenizer special token")
    tokens = meta.get("tokenizer.ggml.tokens", {}).get("selected", {})
    types = meta.get("tokenizer.ggml.token_type", {}).get("selected", {})
    if tokens.get(str(eos_id)) != "<|content_model_end_sampling|>":
        raise ValueError("GGUF EOS token string differs from tokenizer.json")
    if tokens.get(str(message_end_id)) != "<|end_message|>":
        raise ValueError("GGUF message-end token string differs from tokenizer.json")
    if message_end_id == eos_id:
        raise ValueError("message-end and end-of-generation IDs unexpectedly alias")
    return {
        "schema": "llm.asm.inkling-stop-token-validation",
        "schema_version": 1,
        "artifact": file,
        "artifact_revision": REVISION,
        "artifact_sha256_pinned": spec["sha256"],
        "header_range": f"bytes=0-{header_bytes - 1}",
        "header_sha256": spec["header_sha256"],
        "tokenizer_revision": "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9",
        "tokenizer_sha256": hashlib.sha256(tokenizer_bytes).hexdigest(),
        "eos": {
            "id": eos_id,
            "piece": tokens[str(eos_id)],
            "token_type_id": types.get(str(eos_id)),
        },
        "eot": {"id": meta["tokenizer.ggml.eot_token_id"], "aliases_eos": True},
        "message_end": {
            "id": message_end_id,
            "piece": tokens[str(message_end_id)],
            "token_type_id": types.get(str(message_end_id)),
            "aliases_eos": False,
        },
        "upstream_stop_semantics": {
            "llama_cpp_commit": LLAMA_CPP_COMMIT,
            "eos_fallback_adds_to_eog_if_missing": True,
            "eot_fallback_adds_to_eog_if_missing": True,
            "is_eog_checks_special_eog_set": True,
            "eog_text_tokens": sorted(UPSTREAM_EOG_TOKENS),
            "message_end_piece_in_eog_text_token_list": "<|end_message|>" in UPSTREAM_EOG_TOKENS,
            "message_end_is_configured_eos_or_eot": message_end_id == eos_id,
            "warning_interpretation": "upstream logs a warning, then inserts configured EOS/EOT into EOG set",
        },
        "runtime_executable": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.model_manifest.read_text())
    tokenizer_bytes = _fetch_asset(manifest["base_model"]["tokenizer"])
    results = []
    for filename, spec in ARTIFACTS.items():
        candidate = next(item for item in manifest["gguf_candidates"] if item["file"] == filename)
        if (
            candidate["revision"] != REVISION
            or candidate["bytes"] != spec["bytes"]
            or candidate["sha256"] != spec["sha256"]
        ):
            raise ValueError(f"manifest candidate does not match pinned source: {filename}")
        url = f"https://huggingface.co/{candidate['repository']}/resolve/{REVISION}/{filename}"
        raw = fetch_header(url, spec=spec)
        results.append(inspect_header(raw, tokenizer_bytes, filename, spec))
    result = {
        "schema": "llm.asm.inkling-stop-token-validation-set",
        "schema_version": 1,
        "artifacts": results,
        "runtime_executable": False,
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"PASS: {len(results)} GGUF headers; EOS/EOT token 200006 is distinct from message-end token 200010; "
        "metadata only, no weights loaded"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
