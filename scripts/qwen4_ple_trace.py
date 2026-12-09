#!/usr/bin/env python3
"""Convert llama.cpp Qwen4 /tokenize JSON into a deterministic PLE trace."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from qwen4_ple_contract import ROW_BYTES, build_access_trace


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSON from upstream /apply-template and /tokenize")
    parser.add_argument("output", type=Path, help="path for machine-readable row trace")
    parser.add_argument("--model-sha256", required=True, help="SHA-256 of pinned model shard")
    parser.add_argument("--llama-commit", required=True, help="upstream llama.cpp source commit")
    parser.add_argument("--runtime-sha256", required=True, help="SHA-256 of runtime binary")
    args = parser.parse_args()

    source_bytes = args.input.read_bytes()
    source = json.loads(source_bytes)
    token_items = source.get("tokenized", {}).get("tokens")
    if not isinstance(token_items, list) or not token_items:
        parser.error("input must contain a non-empty tokenized.tokens array")
    try:
        token_ids = [int(item["id"]) for item in token_items]
    except (KeyError, TypeError, ValueError) as exc:
        parser.error(f"invalid tokenized token entry: {exc}")

    accesses = build_access_trace(token_ids)
    flat_rows = [row for access in accesses for row in access["rows"]]
    output = {
        "format": "qwen4-ple-prefill-row-trace-v1",
        "source": {
            "tokenized_json_sha256": hashlib.sha256(source_bytes).hexdigest(),
            "model_shard_sha256": args.model_sha256,
            "llama_cpp_commit": args.llama_commit,
            "runtime_binary_sha256": args.runtime_sha256,
            "prompt_sha256": hashlib.sha256(source["rendered_prompt"].encode()).hexdigest(),
            "capture": "upstream CPU-only /apply-template and /tokenize endpoints",
        },
        "trace": {
            "token_count": len(token_ids),
            "rows_per_token": 16,
            "row_count": len(flat_rows),
            "row_bytes": ROW_BYTES,
            "payload_bytes": len(flat_rows) * ROW_BYTES,
            "unique_rows": len(set(flat_rows)),
            "unique_4k_pages": len({row * ROW_BYTES // 4096 for row in flat_rows}),
            "token_ids": token_ids,
            "accesses": accesses,
        },
        "limits": [
            "This is a model-tokenizer-derived Qwen4 prompt-prefill trace, not an instrumented inference callback.",
            "It covers one 32-token chat prompt only; it does not model generated-token history, layers, concurrency, or cache policy.",
            "No PLE tensor rows were loaded and no performance measurement or llm.asm inference was performed.",
        ],
    }
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(f"Qwen4 PLE trace: {len(token_ids)} tokens, {len(flat_rows)} row accesses, "
          f"{len(set(flat_rows))} unique rows, "
          f"{output['trace']['unique_4k_pages']} pages")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
