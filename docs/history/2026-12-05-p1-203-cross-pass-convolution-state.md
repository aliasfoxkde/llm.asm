# P1.203 — Preserve shared convolution state across core passes

- **Date:** 2026-12-05
- **Result:** complete; all three full-attention core visits ran in sequence using one allocated 48-slot recurrent state owner.
- **Passes:** layer 11 pass 0 uses slot 11, pass 1 slot 29, and pass 2 slot 41. Each slot is seeded from that pass's captured role histories, then K, V, attention-output, and FFN-output transitions execute in sequence.
- **Isolation:** before each pass, all other state-slot rows are snapshotted. After the visit, earlier completed slots and all untouched slots are byte-for-byte unchanged. Each operator also leaves other channels unchanged, and all four tails match their captured current-token sequences.
- **Parity:** each visit remains within the static `1e-5` / dynamic `2e-5` source-equation tolerance; per-role outputs are bitwise identical between bulk, two-chunk and reset/replay execution.
- **Evidence:** [cross-pass validation JSON](evidence/2026-12-05-p1-203-cross-pass-state-validation.json), [test output](evidence/2026-12-05-p1-203-tests.txt), and [documentation checks](evidence/2026-12-05-p1-203-docs-check.txt).
- **Boundary:** this is a scalar state-owner test using captured upstream tensors, not end-to-end model execution. Adapter, generation, quality, and performance remain unvalidated.
- **Next:** P1.204, review the remaining Stage D operators and choose the next source-pinned model-backed capture (complete).
