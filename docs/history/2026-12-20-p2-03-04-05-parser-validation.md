# P2-03/04/05 — GGUF parser validation (2026-12-20)

**Date:** 2026-12-20
**Task IDs:** P2-03, P2-04, P2-05 (atomic task register)
**Repository / branch:** `aliasfoxkde/llm.asm` @ `stable`
**Start commit:** `153ae866` · **End commit:** `8d6b9879` (committed together with P1-04, P2-02, P2-09)
**Agent/runtime:** unknown (prior session)
**Skills:** none recorded
**Tools:** `python3 scripts/test_gguf_raw_metadata_inventory.py`
**Scope:** harden and validate the raw GGUF header/metadata reader against malformed input; pin the quant-type registry.
**Files/artifacts:** [scripts/gguf_raw_metadata_inventory.py](../../scripts/gguf_raw_metadata_inventory.py), [scripts/test_gguf_raw_metadata_inventory.py](../../scripts/test_gguf_raw_metadata_inventory.py)
**Tests:** `python3 scripts/test_gguf_raw_metadata_inventory.py` → exit 0, 10 tests OK (0.079s)
**Measurements:** not applicable (no hardware measurement)
**Decisions:** D-014 (direct mmap GGUF) cites this validation as the parser foundation.
**Evidence class:** test-verified
**Limitations/blockers:** parser-only; no payload reads, no dequantization (P2-06), no loader (P2-08). Fuzz is seeded and deterministic (seed 20261220, 150 mutations).
**Next task:** P2-06 (trusted CPU dequant reference for the first target type).

## Reader hardening in `8d6b9879`

- `MAX_STRING_BYTES = 1<<30` bound on every field-length read: a corrupted length field fails closed instead of attempting a huge allocation.
- Tensor alignment validation: `absolute_offset % alignment` must be zero.
- Tensor overlap detection on a sorted interval view (`itertools.pairwise`): directory order is not guaranteed to be offset order.

## New tests (6 of 10)

| Test | Covers | Register acceptance |
|---|---|---|
| `test_truncated_file_fails_closed` | 4 truncation points (4, 16, half, len−1) all raise `ValueError` | P2-03 fuzz / P2-04 truncation |
| `test_tensor_beyond_file_and_overflow_rejected` | offset 2^63 (overflow) and 2^40 (beyond file) rejected | P2-04 bounds/overflow |
| `test_unaligned_tensor_offset_rejected` | offset 1 against alignment 32 rejected | P2-04 alignment |
| `test_overlapping_tensors_rejected` | Q2 tensor at relative offset 0 overlaps the F32 payload | P2-04 overlap |
| `test_registry_type_ids_and_block_sizes_match_pinned_traits` | all 15 `GGML_TYPES` entries match ggml traits at the pinned llama.cpp revision | P2-05 exact type IDs/block sizes |
| `test_fuzz_mutations_fail_closed_or_stay_consistent` | 150 seeded mutations (byte replace, truncation, bit flip) fail closed or stay consistent | P2-03 malformed-file fuzz |

Pre-existing tests (4): raw type IDs and quantized size, unknown type fails closed, special-token metadata projection without full-vocab expansion, selected array index range.

## Registry

`GGML_TYPES` pins 15 types (F32, Q8_0, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS, BF16, Q2_0) with block element counts and bytes per block from ggml type traits at the pinned llama.cpp revision. Unknown types fail closed instead of being guessed.
