# P1.182 — Multi-token indexed dispatch validation

**Date:** 2026-12-05
**Status:** Complete for two-position route grouping and output scatter using captured upstream projections.

## Capture lineage

The existing local pinned llama.cpp trace contains all 8 prompt token positions for all 45 IQ4_NL `MUL_MAT_ID` graph uses across 21 tensors. Its SHA-256 is `e61706dead20702ad82ca8e860f7cc41436e8a7756b2252c1314394391b9d7a6`. I extracted token positions 0 and 7 into a bounded capture, retaining route IDs and upstream projection vectors. Position 7's IDs and output vectors match the committed P1.179 final-token trace byte-for-byte (SHA-256 `869eeae62e576de6b92f5b2f31dd13da4f771ec29113cd43865eb57a6ca5d22f`). The pinned model SHA-256 is `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`; pinned llama.cpp revision is `171527522610996f5f0acf12334e185156ca8f44`.

## Validation

The P1.181 C API grouped all 720 active routes from the two captured positions. An independent Python ordering oracle verified expert IDs and token/selection order. Captured upstream per-route output vectors were arranged in expert-group order and scattered back to original slots. All 1,658,880 output values matched upstream exactly (maximum absolute error 0). There were no inactive routes in this prompt; inactive handling is separately exercised by the P1.181 synthetic `-1` tests. The bounded compressed capture is 7.6 MB.

Reproduction: run `scripts/verify_inkling_iq4_nl_moe_dispatch.py` with the committed compressed trace, committed P1.179 final-token reference, and a shared build of `shared/inkling_moe_dispatch.c`. The exact command/result and hashes are in the [machine-readable result](evidence/2026-12-05-p1-182-multitoken-dispatch.json); the [lineage record](evidence/2026-12-05-p1-182-capture-lineage.txt) identifies the originating local full trace and extraction procedure.

## Boundary and next task

This validates route grouping and output placement for the first and last prompt positions using outputs captured from upstream. It does not rerun the quantized IQ4_NL×Q8_0 row operator at position 0; P1.180's numerical row parity remains final-token only. There is no production loader, scheduler, Inkling loop, adapter, generation, quality suite or performance claim. Next P1.183 composes the grouping contract with the validated row API using synthetic expert tensors and an independent C oracle.
