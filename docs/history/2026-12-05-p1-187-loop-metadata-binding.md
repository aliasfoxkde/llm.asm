# P1.187 — Inkling loop plan bound to source metadata

**Date:** 2026-12-05  
**Status:** Complete for fixed-loop visit and state-slot planning.

## Result

Added `InklingLoopConfig.from_gguf_metadata` to consume the loop fields from the validated pinned source inventory: physical block count, start/end, pass count, gate rank and varying-loop flag. It rejects missing fields, non-integer dimensions/counts, a non-boolean varying flag, invalid loop dimensions and varying loops, which remain unsupported by the reference.

The pinned IQ3_S metadata produces the same configuration as the P1.17 fixture and the same 48 ordered layer visits with 48 unique cache slots. The [five-test log](evidence/2026-12-05-p1-187-loop-metadata-tests.txt) includes the source-derived plan and malformed metadata cases. No tensor payload or execution graph is involved.

## Boundary and next step

This makes the schedule metadata-driven but does not bind model weights, allocate recurrent state payloads, execute operators, apply adapters or generate tokens. The next atomic step is a bounded graph/state harness that binds visit records to validated tensor descriptors and explicit per-visit state-slot identities, still without claiming inference until all operator slices have source-backed oracles.
