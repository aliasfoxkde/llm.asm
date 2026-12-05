# P1.181 — Indexed expert dispatch contract

**Date:** 2026-12-05
**Status:** Complete for the standalone route grouping and output scatter contract.

## Contract

Added `inkling_moe_build_dispatch` and `inkling_moe_scatter_outputs`. Active route records retain source expert ID, token index, selection index, original output slot, and output element offset. Groups are ordered by ascending expert ID; routes within a group preserve token-major then selection-major source order. An expert ID of `-1` is inactive and contributes no route record; scatter initializes all output elements to zero before placing active route values, so inactive slots remain zero.

The contract follows pinned llama.cpp `ggml-cpu.c` at `171527522610996f5f0acf12334e185156ca8f44`. Its `MUL_MAT_ID` row construction loops token index outside selection index, appends each active route to the matching expert bucket, and zeroes `-1` output slots. See the [source excerpt](evidence/2026-12-05-p1-181-mmid-source-contract.txt).

## Validation

`make test-inkling-moe-dispatch` passed. A synthetic 3-expert, 3-token, 3-selection fixture verified stable groups, original output slots, element offsets, inactive zero-fill, invalid negative/out-of-range IDs, route/offset capacity checks and duplicate scatter-slot rejection. The compiled binary passed `scripts/audit_isa.py --no-avx`.

Test fixture and implementation: [test](../../01-qwen3-inference/test_inkling_moe_dispatch.c), [dispatch API](../../shared/inkling_moe_dispatch.h), [implementation](../../shared/inkling_moe_dispatch.c).

## Boundary and next task

This is a standalone dispatch contract, not a connected scheduler. It does not load the Inkling model or adapters, run the Inkling loop, generate tokens, establish semantic quality, or measure performance. P1.182 validated two captured token positions through group/scatter. Next: P1.183 composes this contract with IQ4_NL×Q8_0 projection using a synthetic expert fixture.
