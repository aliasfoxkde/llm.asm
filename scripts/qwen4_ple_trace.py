#!/usr/bin/env python3
"""Convert llama.cpp Qwen4 /tokenize JSON into a deterministic PLE trace."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from qwen4_ple_contract import (
    PAGE_BYTES,
    ROW_BYTES,
    TENSOR_DATA_OFFSET,
    build_access_trace,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSON from upstream /apply-template and /tokenize")
    parser.add_argument("output", type=Path, help="path for machine-readable row trace")
    parser.add_argument(
        "--rows-output", type=Path, help="optional one-row-index-per-line CUDA input"
    )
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
    unique_rows = set(flat_rows)
    unique_pages = set()  # type: ignore[var-annotated]
    for row in unique_rows:
        start = TENSOR_DATA_OFFSET + row * ROW_BYTES
        end = start + ROW_BYTES - 1
        unique_pages.update(range(start // PAGE_BYTES, end // PAGE_BYTES + 1))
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
            "tensor_data_offset": TENSOR_DATA_OFFSET,
            "payload_bytes": len(flat_rows) * ROW_BYTES,
            "unique_rows": len(unique_rows),
            "unique_row_payload_bytes": len(unique_rows) * ROW_BYTES,
            "unique_4k_pages": len(unique_pages),
            "file_page_indices": sorted(unique_pages),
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
    if args.rows_output:
        args.rows_output.write_text("".join(f"{row}\n" for row in flat_rows))
    print(
        f"Qwen4 PLE trace: {len(token_ids)} tokens, {len(flat_rows)} row accesses, "
        f"{len(set(flat_rows))} unique rows, "
        f"{len(unique_pages)} source pages"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
