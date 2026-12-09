# P1.57 all actual Q6_K generic-reader parity

- **Date:** 2026-12-04
- **Status:** complete for all 49 Q6_K tensors in the pinned IQ3_S GGUF.
- Each tensor was fetched as an exact sequential HTTP byte range, then passed through `GGUF.read_f32` with one tensor resident at a time. Payload hashes and decoded F32 hashes matched the P1.53/P1.54 evidence for all 49 tensors (207,083,520 bytes total).
- The reference hashes came from the compiled source-formula C oracle and passed bitwise Python/C parity. This P1.57 run specifically verifies the generic-reader dispatch for the full actual Q6_K tensor set.
- Evidence stores hashes and metadata only; the fetched payloads were transient.

## Verification

- `python3 scripts/test_verify_q6_k_reader_actual_inventory.py` — 2 tests passed, including valid reader parity and payload-hash mismatch rejection.
- Actual reader verification — PASS, 49/49 tensors / 207,083,520 bytes.
- `make docs-check` — passed.

## Limits and next task

This is format/reader validation, not model conversion, Inkling2Loop runtime support, inference, quality, throughput or GPU evidence. **P1.58** runs focused conversion/reader regressions for compatibility with existing supported behavior.
