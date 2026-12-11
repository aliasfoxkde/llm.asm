# P1.59 actual IQ4_NL/Q4_K/Q5_K generic-reader parity

- **Date:** 2026-12-04
- **Status:** complete for all pinned actual tensors of these three formats.
- **Coverage:** 21 IQ4_NL + 22 Q4_K + 29 Q5_K tensors = 72 tensors / 4,503,223,296 bytes.
- Each exact immutable-revision byte range was checked for HTTP 206 and exact Content-Range, then passed through `GGUF.read_f32` one tensor at a time. Payload hashes and decoded F32 hashes matched P1.41/P1.42, P1.45/P1.46 and P1.49/P1.50 oracle evidence.
- Only per-tensor hashes/metadata are retained; payloads were transient.

## Verification

- `python3 scripts/test_verify_quant_readers_actual_inventory.py` — 2 tests passed, covering synthetic block parity for all three reader dispatches and payload-hash mismatch rejection.
- Actual reader verification — PASS, 72/72 tensors / 4,503,223,296 bytes.
- `make docs-check` — passed.

## Limits and next task

This verifies quantized block decoding through the generic tensor reader. It does not validate model conversion, architecture mapping, Inkling inference, quality, performance or GPU behavior. **P1.60** refreshes the reachable CPU-only Qwen3 baseline under the recorded benchmark protocol.
