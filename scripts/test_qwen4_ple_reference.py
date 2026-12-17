#!/usr/bin/env python3
"""Check pinned Qwen4 PLE metadata and source-derived row-index vectors."""

from qwen4_ple_contract import (
    EOS_TOKEN_ID,
    OFFSETS,
    PAGE_BYTES,
    ROW_BYTES,
    TENSOR_DATA_OFFSET,
    VOCAB_SIZES,
    build_access_trace,
    reference_rows,
)

CONTEXT = (12345, 6789, 54321)
EXPECTED_ROWS = (
    6166569,
    11521376,
    20257899,
    32533289,
    47571229,
    54968272,
    62106496,
    72726423,
    87501066,
    99000274,
    104733235,
    117056477,
    127141087,
    135261729,
    141092477,
    159656236,
)


def main() -> int:
    if len(OFFSETS) != 16 or len(VOCAB_SIZES) != 16:
        raise SystemExit("expected 16 Qwen4 PLE hash heads")
    if any(OFFSETS[i + 1] != OFFSETS[i] + VOCAB_SIZES[i] for i in range(15)):
        raise SystemExit("GGUF PLE head ranges are not contiguous")
    if sum(VOCAB_SIZES) != 160003086:
        raise SystemExit("Qwen4 PLE head-range total changed")
    if reference_rows(CONTEXT) != EXPECTED_ROWS:
        raise SystemExit("reference PLE hash vector mismatch")
    trace = build_access_trace([11, 22, 33, 44])
    if trace[0]["context"] != [11, EOS_TOKEN_ID, EOS_TOKEN_ID]:
        raise SystemExit("missing-history EOS padding mismatch")
    if trace[2]["context"] != [33, 22, 11]:
        raise SystemExit("newest-first history ordering mismatch")
    eos_trace = build_access_trace([11, EOS_TOKEN_ID, 33])
    if eos_trace[2]["context"] != [33, EOS_TOKEN_ID, EOS_TOKEN_ID]:
        raise SystemExit("prior-EOS history reset mismatch")
    boundary_rows = {15, 16, 31}
    pages = set()  # type: ignore[var-annotated]
    for row in boundary_rows:
        first = (TENSOR_DATA_OFFSET + row * ROW_BYTES) // PAGE_BYTES
        last = (TENSOR_DATA_OFFSET + row * ROW_BYTES + ROW_BYTES - 1) // PAGE_BYTES
        pages.update(range(first, last + 1))
    if len(pages) != 3:
        raise SystemExit("tensor-offset page-boundary calculation mismatch")
    print("Pinned Qwen4 PLE reference vector: PASS")
    print("Qwen4 PLE model-token access-trace rules: PASS")
    return 0


def test_ple_reference_vectors():
    """Pytest-collectable wrapper so CI runs the pinned PLE contract checks."""
    assert main() == 0


if __name__ == "__main__":
    raise SystemExit(main())
