# P1.54 all actual Q6_K tensor parity

- **Date:** 2026-12-04
- **Status:** complete for all 49 Q6_K tensors in the pinned IQ3_S GGUF inventory.
- **Scope:** The 48 tensors not covered by P1.53, totaling 205,148,160 bytes, were fetched as sequential HTTP byte ranges from the immutable artifact revision. Every response had HTTP 206 and an exact Content-Range matching the checked-in 704-tensor inventory. The compiled C transcription and Python decoder matched bitwise for every block.
- **Combined coverage:** P1.53 plus P1.54 cover 49 tensors / 207,083,520 bytes. Evidence retains payload/decoded hashes and tensor metadata only; fetched bytes were streamed and not retained.
- **Reproducibility:** `python3 scripts/verify_actual_q6_k_inventory.py docs/history/evidence/2026-12-04-t5500-inkling-iq3s-runtime-tensors.json --exclude blk.1.attn_k.weight --out RESULT.json`.

## Verification

- `python3 scripts/test_verify_actual_q6_k_inventory.py` — 3 tests passed, including compiled-oracle parity, short-stream rejection and inventory-size rejection.
- Actual ranges — PASS, 48/48 tensors and 205,148,160 bytes; all blocks match Python/C bitwise.
- Inventory SHA-256: `30a32f0c1dba89ec8def19c18de167cfaf08bc16a8a7e18b19460750b74ade39`.

## Limits and next task

This verifies Q6_K format decoding for this artifact. It does not validate conversion, model architecture, inference, quality, speed, or GPU behavior. **P1.55** integrates Q6_K into the generic GGUF tensor reader while retaining the existing Qwen3-only converter gate and experimental status.
