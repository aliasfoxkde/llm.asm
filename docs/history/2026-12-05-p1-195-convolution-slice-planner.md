# P1.195 — Metadata-backed recurrent convolution slice planner

**Date:** 2026-12-05  
**Status:** Complete for all pinned physical-layer convolution descriptors.

## Result

Added `build_conv_state_slices` to derive the four recurrent channel regions per physical layer from pinned GGUF metadata and validated tensor descriptors. It validates static F32 `[l_cache, channels]` filters, validates dynamic K/V BF16 projection descriptors on full-attention layers, and requires those projections to be absent from sliding-window layers. It rejects missing tensors, type/shape drift, attention-head dimension drift, overlap/gaps and capacity overflow.

All 24 layers resolve four adjacent, non-overlapping slices (96 total); their maximum end matches the 6,656-channel state capacity. Layer 5 resolves K `[0,1024)`, V `[1024,2048)`, attention output `[2048,4352)`, and FFN output `[4352,6656)`. The P1.192 static FFN, P1.193 dynamic K and P1.194 dynamic V model captures were rerun through the new planner and remained valid at their prior error bounds.

See the [slice planner tests](evidence/2026-12-05-p1-195-convolution-slice-tests.txt), the refreshed [P1.192](evidence/2026-12-05-p1-192-validation.json), [P1.193](evidence/2026-12-05-p1-193-validation.json), and [P1.194](evidence/2026-12-05-p1-194-validation.json) validation results, and the [pinned source contract](../research/2026-12-05-inkling-convolution-source-contract.md).

## Boundary

The planner binds source tensor descriptors to per-layer channel offsets; it does not execute convolution, map the offsets into production graph buffers, implement attention KV storage, or support generation. P1.196 captures the remaining layer 5 attention-output and FFN-output static convolution uses to verify all four state slices with model data.
