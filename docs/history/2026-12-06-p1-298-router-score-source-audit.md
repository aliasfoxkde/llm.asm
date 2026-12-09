# P1.298 — audit router score inputs

## Result

The pinned `llama-graph.cpp` creates router logits with `build_lora_mm(gate_inp, cur)` and emits `ffn_moe_logits`; the configured Inkling gate applies sigmoid before selection bias. The model catalog binds `blk.11.ffn_gate_inp.weight` as F32 `[2304,128]` (1,179,648 bytes). The extracted catalog payload exactly matches the weight captured by the upstream callback at slots 11, 29, and 41.

At each visit, the `[2304,8]` router activation is the same-run learned FFN norm-weight MUL output, and logits have shape `[128,8]`. Existing P1.294/P1.297 branch validation computes this activation at slots 29/41, while slot 11 uses its independently pinned norm-weight input. The next bounded connector can therefore compute router logits from the branch activation and catalog-bound matrix, then measure drift against upstream logits before adding sigmoid or selection bias.

## Evidence

- [Audit JSON](evidence/2026-12-06-p1-298-audit.json)
- [Pinned P1.228 router capture](evidence/2026-12-05-p1-228-router.tsv.gz)
- [Pinned graph build record](evidence/2026-12-05-p1-228-build.txt)
- [Audit script](../../scripts/audit_inkling_router_score_sources.py)
- [P1.228 F64 reference report](2026-12-05-p1-228-router-logits-validation.md)

## Boundary and next task

This audit binds score inputs but does not compute logits in the project branch. Next: P1.299 — compute logits from the branch activation and catalog payload, compare all 1,024 values per visit against the reference, and record max/RMS error before extending to gate probabilities.
