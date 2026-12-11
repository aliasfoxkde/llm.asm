# P1.37 Inkling source-backed execution contract

- **Date:** 2026-12-04
- **Status:** complete for all layer tensor families and stateful graph operators; runtime implementation remains unsupported.
- **Source:** `ggml-org/llama.cpp` commit `171527522610996f5f0acf12334e185156ca8f44`; source file hashes and operation/family mappings are in the [machine-readable contract](evidence/2026-12-04-p1-37-layer-family-contract.json), [pinned Inkling2 source](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/inkling2.cpp), and [pinned loop source](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/inkling2-loop.cpp).
- **Inventory:** pinned IQ3_S GGUF metadata, 704 tensor records: 40 layer families / 699 layer tensors and five global tensors.

The contract records each layer family’s pinned tensor count and exact layer coverage, its role in the reference graph, and source locations. It covers attention projections and normalization, relative/sink attention, residual depth mixing, causal convolution, MoE, and the repeated-core query/control tensors. The graph summary captures the 24-layer prelude/core/suffix order, three visits to `[6,18)`, independent recurrent state per visit with aliased physical weights, cross-pass controls, and output projection path.

The deterministic checker compares all 40 family names and counts to the P1.24 metadata summary and rejects missing/duplicate families, changed layer coverage, or any runtime-supported claim. Five global tensor names are identified by the source loader (embedding, token norm, output projection, output norm, output residual query) but their exact artifact records are not expanded by the P1.24 family summary; P1.38 will reconcile them. The contract sets `runtime_executable: false`. No model payload was read and no conversion, inference, kernel, GPU, or performance work was performed.

## Verification

- `python3 scripts/test_inkling_execution_contract.py` — 4 tests passed, including missing family, invalid coverage and runtime-claim rejection.
- `python3 scripts/check_inkling_execution_contract.py docs/history/evidence/2026-12-04-p1-37-layer-family-contract.json docs/history/evidence/2026-12-04-p1-24-inkling-full-inventory-summary.json` — PASS, 40 families / 699 layer tensors; runtime unsupported.

## Next atomic task

**P1.38 — Expand the five global tensor records into exact source names, dimensions, types, and source loader roles, then validate against the pinned metadata inventory.** Keep the result metadata-only; do not enable full-model conversion or inference.
