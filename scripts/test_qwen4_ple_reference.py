#!/usr/bin/env python3
"""Check the pinned Qwen4 PLE metadata and upstream-derived hash vector."""

MULTIPLIERS = (23703573157769, 20109073645365, 8052911324071)
OFFSETS = (
    0,
    10000019,
    20000098,
    30000201,
    40000322,
    50000461,
    60000602,
    70000771,
    80000960,
    90001183,
    100001412,
    110001659,
    120001912,
    130002173,
    140002444,
    150002747,
)
VOCAB_SIZES = (
    10000019,
    10000079,
    10000103,
    10000121,
    10000139,
    10000141,
    10000169,
    10000189,
    10000223,
    10000229,
    10000247,
    10000253,
    10000261,
    10000271,
    10000303,
    10000339,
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
MASK64 = (1 << 64) - 1


def reference_rows(context: tuple[int, ...]) -> tuple[int, ...]:
    rows = []
    for ngram_size in range(2, 4):
        mixed = context[0] * MULTIPLIERS[0] & MASK64
        for index in range(1, ngram_size):
            mixed ^= context[index] * MULTIPLIERS[index] & MASK64
        head_base = (ngram_size - 2) * 8
        for group in range(8):
            head = head_base + group
            rows.append(OFFSETS[head] + mixed % VOCAB_SIZES[head])
    return tuple(rows)


def main() -> int:
    if len(OFFSETS) != 16 or len(VOCAB_SIZES) != 16:
        raise SystemExit("expected 16 Qwen4 PLE hash heads")
    if any(OFFSETS[i + 1] != OFFSETS[i] + VOCAB_SIZES[i] for i in range(15)):
        raise SystemExit("GGUF PLE head ranges are not contiguous")
    if sum(VOCAB_SIZES) != 160003086:
        raise SystemExit("Qwen4 PLE head-range total changed")
    if reference_rows(CONTEXT) != EXPECTED_ROWS:
        raise SystemExit("reference PLE hash vector mismatch")
    print("Pinned Qwen4 PLE reference vector: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
