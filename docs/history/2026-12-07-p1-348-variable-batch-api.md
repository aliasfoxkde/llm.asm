# P1.348 — Checked variable-token BF16 batch API

Added `inkling_bf16_project_batch_sse2`, a checked token-major API for any positive batch size. It processes full groups of four with the P1.347 weight-reuse kernel and handles the remainder with the existing single-token SSE2 path. The wrapper validates the tensor descriptor, per-token input width, nonzero token count, and multiplication bounds for input/output byte offsets before walking the buffers.

Deterministic checks for token counts 1 through 9 pass exactly against the individually validated SSE2 projection results, including mixed 4+remainder cases. The API rejects zero tokens and a count that would overflow pointer offsets. Guard words remain intact. The batch4 inner loop's exact grouped-C parity, upstream tolerance, tail widths and no-AVX checks continue to pass. The same built library passes on Ryzen 7 5700U and T5500 Xeon X5675.

Evidence: [local validation](evidence/2026-12-07-p1-348-validation.json) and [T5500 validation](evidence/2026-12-07-p1-348-validation-t5500.json).

**Boundary:** this is a low-level CPU batch API; it does not connect the API to a complete Inkling graph/runtime or establish model throughput. Next, P1.349 measures batch sizes 1–9 to verify where batching helps and to make the group-size policy evidence-based.
