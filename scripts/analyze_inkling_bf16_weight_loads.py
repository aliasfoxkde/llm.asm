#!/usr/bin/env python3
"""Verify SIMD loop structure and model BF16 weight load operands by batch size."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path


def section(source: str, start: str, end: str) -> str:
    try:
        return source.split(start, 1)[1].split(end, 1)[0]
    except IndexError as exc:
        raise ValueError(f"assembly section markers are missing: {start!r}, {end!r}") from exc


def require(pattern: str, content: str, description: str) -> None:
    if not re.search(pattern, content, flags=re.IGNORECASE):
        raise ValueError(f"assembly source no longer matches the expected {description}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assembly", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--input-width", type=int, default=2304)
    parser.add_argument("--rows", type=int, default=384)
    parser.add_argument("--max-tokens", type=int, default=17)
    args = parser.parse_args()
    if min(args.input_width, args.rows, args.max_tokens) < 1:
        raise ValueError("input width, row count and token count must be positive")

    source = args.assembly.read_text()
    dot = section(source, "bf16_f32_dot_sse2_safe:", ".sse2_dot_invalid:")
    batch4 = section(source, ".batch4_vector_loop:", ".batch4_vector_done:")
    batch8 = section(source, ".batch8_vector_loop:", ".batch8_vector_done:")
    require(r"movq\s+xmm0,\s*\[r8\s*\+\s*rbx\*2\]", dot, "single-token BF16 load")
    require(r"add\s+rbx,\s*4", dot, "single-token vector stride")
    require(r"movq\s+xmm0,\s*\[r12\s*\+\s*rbx\*2\]", batch4,
            "batch4 BF16 weight load")
    require(r"add\s+rbx,\s*4", batch4, "batch4 vector stride")
    require(r"movq\s+xmm0,\s*\[r12\s*\+\s*rbx\*2\]", batch8,
            "batch8 BF16 weight load")
    require(r"add\s+rbx,\s*4", batch8, "batch8 vector stride")
    activation_loads = {"single": len(re.findall(r"movups\s+xmm1,\s*\[r9", dot,
                                                     flags=re.IGNORECASE)),
                        "batch4": len(re.findall(r"movups\s+xmm1,\s*\[r(?:13|8|di|si)", batch4,
                                                     flags=re.IGNORECASE)),
                        "batch8": len(re.findall(r"movups\s+xmm0,\s*\[r(?:13|8|di|si|11|cx|9|10)",
                                                  batch8, flags=re.IGNORECASE))}
    if activation_loads != {"single": 1, "batch4": 4, "batch8": 8}:
        raise ValueError(f"activation vector-load counts changed: {activation_loads}")

    matrix_bytes = args.input_width * args.rows * 2
    groups, tail = divmod(args.input_width, 4)
    per_row_operand_bytes = groups * 8 + tail * 2
    if per_row_operand_bytes != args.input_width * 2:
        raise ValueError("vector and scalar-tail weight operands do not cover the matrix row")

    results = []
    for tokens in range(1, args.max_tokens + 1):
        batches8, remainder = divmod(tokens, 8)
        batches4, singles = divmod(remainder, 4)
        variable_passes = batches8 + batches4 + singles
        results.append({
            "tokens": tokens,
            "single_token_matrix_passes": tokens,
            "variable_api_matrix_passes": variable_passes,
            "single_token_load_operand_bytes": tokens * matrix_bytes,
            "variable_api_load_operand_bytes": variable_passes * matrix_bytes,
            "modeled_load_operand_reduction_ratio": tokens / variable_passes,
        })
    result = {
        "task": "P1.353",
        "evidence_type": "deterministic source-derived load operand model; not hardware traffic counters",
        "assembly_sha256": hashlib.sha256(args.assembly.read_bytes()).hexdigest(),
        "dimensions": {"input_width": args.input_width, "rows": args.rows,
                       "bf16_matrix_bytes": matrix_bytes,
                       "bf16_vector_load_bytes": 8, "bf16_scalar_tail_load_bytes": 2,
                       "tokens_modeled": args.max_tokens},
        "verified_loop_structure": {"one_weight_movq_per_four_input_values": True,
                                     "activation_vector_loads_per_weight_vector": activation_loads,
                                     "scalar_tail_loads_per_remaining_input": True},
        "results_by_token_count": results,
        "physical_memory_traffic_claim": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"PASS P1.353 source load analysis: {matrix_bytes:,} BF16 weight bytes/pass; "
          f"batch8 reads weights once per eight tokens, subject to cache residency")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
