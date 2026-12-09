# P1.304 selected router-weight normalization arithmetic audit

## Scope

Pin the upstream CPU `SUM_ROWS → SCALE → DIV` semantics and verify them against the P1.233 callback trace before implementing the local normalizer.

## Contract and result

The audit pins upstream source revision `171527522610996f5f0acf12334e185156ca8f44`, model SHA-256 `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`, and hashes of the five source files that define the operation. The Linux CPU reduction loops sequentially over each F32 row using a `ggml_float` (double) accumulator, then casts once to F32. The graph applies F32 scale/bias (`sum * 1.0f + 1e-20f`) and divides F32 selected weights by the F32 denominator. The separate Accelerate reduction path is excluded from this Linux contract.

At state slots 11, 29 and 41, all eight sums per slot match bitwise when independently reduced in F64 then rounded to F32; all denominators match F32 scale/bias bitwise; all 64 normalized values match F32 division bitwise; and selected inputs match the P1.232 gather bitwise. P1.233 and P1.232 compressed capture hashes are in the machine-readable evidence.

## Validation

- `make audit-inkling-router-weight-normalization INKLING_MODEL=/nas/Temp/llm.asm-models/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` — passed.
- `python3 scripts/test_inkling_ffn_router_weight_norm_capture.py -v` — 3 tests passed.
- Python byte compilation, targeted Ruff check and `make docs-check` — passed.

## Boundary and next step

This is a source and arithmetic audit only. It does not implement the operator, integrate computed normalized values into aggregation, or establish full runtime, GPU or performance support. Next atomic task: implement and test the portable baseline CPU normalizer against this contract.

## Evidence

- [Validation JSON](evidence/2026-12-06-p1-304-validation.json)
- [Audit script](../../scripts/audit_inkling_router_weight_normalization.py)
- [P1.233 normalization capture](evidence/2026-12-06-p1-233-norm.tsv.gz)
- [P1.232 selected-weight capture](evidence/2026-12-06-p1-232-weights.tsv.gz)
