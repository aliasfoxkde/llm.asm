# P1.185 — Full-prompt IQ4_NL indexed projection validation

**Date:** 2026-12-05
**Status:** Complete for all 8 token positions in the fixed prompt.

## Results

Extended the P1.184 bounded range verifier to all prompt positions. It checked **45 `MUL_MAT_ID` nodes across 21 tensors and 2,880 active routes** against the exact pinned IQ3_S source model and the pinned llama.cpp capture. Every route matched the independent C oracle exactly (maximum assembly/C error 0). Maximum upstream difference was `0.0008160769939422607`, below the fixed `0.005` limit.

The source reader verified the complete 11,425,259,648-byte model SHA-256 before tensor access. It streamed 1,867,732,992 bytes over 3,753 row-range reads; no range exceeded 663,552 bytes (1,024 rows). The 58 MB all-token activation/output trace remains in the local build artifact directory under the bulky-data policy. Its digest and lineage are preserved with the [machine-readable validation result](evidence/2026-12-05-p1-185-alltoken-iq4-nl-projection.json), [test log](evidence/2026-12-05-p1-185-alltoken-tests.txt), and [lineage record](evidence/2026-12-05-p1-185-capture-lineage.txt).

## Boundary and next task

This completes model-backed arithmetic validation for every IQ4_NL indexed graph use in this prompt, across all captured token positions. It is still a standalone oracle path: no production GGUF loader, Inkling2Loop state execution, adapters, token generation, semantic quality suite or performance benchmark is provided. Next P1.186 implements the fail-closed Inkling CPU model-loading boundary.
