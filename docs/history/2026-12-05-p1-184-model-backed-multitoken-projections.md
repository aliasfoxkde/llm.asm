# P1.184 — Model-backed multi-token IQ4_NL projection validation

**Date:** 2026-12-05
**Status:** Complete for captured prompt positions 0 and 7.

## Bounded range-reader API

Added `inkling_iq4_nl_dispatch_project_ranges`, an additive variant of the P1.183 composition API. The caller supplies the verified full tensor byte size, a maximum row chunk, and a typed expert-row callback. The implementation groups routes by expert, packs each active Q8_0 activation, reads each selected expert row chunk once, reuses that chunk for every route assigned to the expert, computes the IQ4_NL rows, and scatters outputs to original slots. The existing contiguous-memory API remains as a wrapper for synthetic tests.

The exact IQ3_S model file recorded in P1.179/P1.180 was opened read-only. `VerifiedTensorPayloads` hashed the full 11,425,259,648-byte model before projection ranges were read.

## Results

Validated positions 0 and 7 for all **45 IQ4_NL `MUL_MAT_ID` nodes across 21 tensors**. All **720 active routes** passed. The assembly output matched the independent C oracle exactly (max error 0); the maximum upstream error was `1.9073486328125e-6`, below the fixed `0.005` tolerance. The verifier read 976,416,768 source bytes in 1,962 bounded range calls; maximum payload per call was 663,552 bytes (1,024 rows).

See the [projection result](evidence/2026-12-05-p1-184-iq4-nl-multitoken-projection.json), [captured activations/routes](evidence/2026-12-05-p1-184-iq4-nl-multitoken-routes.tsv.gz), and [command log](evidence/2026-12-05-p1-184-projection-tests.txt).

## Boundary and next task

This validates numerical row projections for two positions of one fixed prompt through the standalone composition API. It does not add the Inkling model loader, recurrent loop, adapter execution, generation, semantic quality or a performance benchmark. Next P1.185 extends the same check to all 8 captured positions.
