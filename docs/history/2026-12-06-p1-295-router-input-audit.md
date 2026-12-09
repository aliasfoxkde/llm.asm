# P1.295 — audit remaining router inputs

## Result

The pinned upstream graph derives `ffn_moe_topk` by applying descending `ggml_argsort_top_k` to `selection_probs`; for this Inkling layer, those are the captured biased F32 router scores. The CPU implementation sorts expert indices with `data[a] > data[b]`, then exposes the first eight entries. The P1.231 sidecar has eight tokens at slots 11, 29, and 41. All 24 score rows are finite and contain no equal values, and computed descending top-8 indices match the captured IDs.

This makes score-to-ID selection the smallest remaining router connector: it needs no additional model payload or callback capture. The next task is P1.296, a baseline-safe CPU top-k operator validated against the captured IDs. Raw router activations, score generation, expert execution, and recurrent updates still depend on upstream captures.

## Evidence

- [Audit JSON](evidence/2026-12-06-p1-295-audit.json)
- [Pinned P1.231 route capture](evidence/2026-12-06-p1-231-topk.tsv.gz)
- [Pinned upstream source snapshot](evidence/2026-12-06-p1-231-build.txt)
- [Audit implementation](../../scripts/audit_inkling_remaining_router_inputs.py)
- [Deterministic tests](../../scripts/test_audit_inkling_remaining_router_inputs.py)

P1.295 is source/capture audit evidence only. It does not demonstrate complete model inference, GPU execution, or performance.
