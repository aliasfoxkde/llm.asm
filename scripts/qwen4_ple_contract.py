#!/usr/bin/env python3
"""Reference Qwen4 PLE row-index contract for trace tooling and tests."""

from __future__ import annotations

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
EOS_TOKEN_ID = 248044
VOCAB_SIZE = 248320
NGRAM_SIZE = 3
HEADS_PER_NGRAM = 8
ROW_BYTES = 256
TENSOR_DATA_OFFSET = 192
PAGE_BYTES = 4096
MASK64 = (1 << 64) - 1


def reference_rows(context: tuple[int, ...]) -> tuple[int, ...]:
    """Return table rows using the source-pinned Qwen4 hash formula."""
    if len(context) != NGRAM_SIZE:
        raise ValueError("Qwen4 PLE context must contain exactly three tokens")
    rows = []
    for ngram_size in range(2, NGRAM_SIZE + 1):
        mixed = context[0] * MULTIPLIERS[0] & MASK64
        for index in range(1, ngram_size):
            mixed ^= context[index] * MULTIPLIERS[index] & MASK64
        head_base = (ngram_size - 2) * HEADS_PER_NGRAM
        for group in range(HEADS_PER_NGRAM):
            head = head_base + group
            rows.append(OFFSETS[head] + mixed % VOCAB_SIZES[head])
    return tuple(rows)


def build_access_trace(token_ids: list[int]) -> list[dict[str, object]]:
    """Build prefill PLE row accesses from the exact input token sequence.

    This mirrors ``llm_graph_input_qwen4exp_ple::set_input``: the current
    token is context slot zero, then prior tokens newest-first; missing history
    and an EOS in prior history reset the remaining context to the PLE EOS ID.
    """
    trace = []
    for position, token_id in enumerate(token_ids):
        if not 0 <= token_id < VOCAB_SIZE:
            raise ValueError(f"token ID {token_id} at position {position} is out of range")
        context = [token_id]
        cut = False
        history = reversed(token_ids[max(0, position - 2) : position])
        for prior in history:
            if cut or prior == EOS_TOKEN_ID:
                cut = True
                context.append(EOS_TOKEN_ID)
            else:
                context.append(prior)
        while len(context) < NGRAM_SIZE:
            cut = True
            context.append(EOS_TOKEN_ID)
        trace.append(
            {
                "position": position,
                "token_id": token_id,
                "context": context,
                "rows": list(reference_rows(tuple(context))),
            }
        )
    return trace
