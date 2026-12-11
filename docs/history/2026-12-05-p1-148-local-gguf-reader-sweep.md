# P1.148 Local IQ3_S GGUF full reader sweep

- **Date:** 2026-12-05
- **Result:** all 704 local generic-reader decoded F32 hashes match the pre-existing independent per-tensor oracle records; zero mismatches.
- **Source identity:** `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`, 11,425,259,648 bytes, SHA256 `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`; the verifier rechecks size and full-file hash before decoding.
- **Method:** the local generic GGUF reader decoded one tensor at a time. It retained only each decoded little-endian F32 SHA256 in the result. Existing per-tensor oracle evidence was joined by tensor identity and source shape/offset/size; the Q2_0 grouping uses the source-pinned block size.
- **Validation:** four deterministic verifier tests pass; Python compilation, `make docs-check` and `git diff --check` pass. The full local sweep completed with 704 hashes and zero mismatches. The complete result is [machine-readable evidence](evidence/2026-12-05-p1-148-local-reader-full-sweep.json), with [test output](evidence/2026-12-05-p1-148-reader-tests.txt) and [documentation check output](evidence/2026-12-05-p1-148-docs-check.txt).
- **Boundary:** no graph, adapter, tokenizer execution or inference was run. This proves reader/oracle parity for this pinned local source only; it does not make Inkling runtime support available. RTX and V100 gates remain closed.
- **Next:** P1.149 — locate and pin deterministic intermediate operator oracles for runtime stage D before implementing graph operators.
