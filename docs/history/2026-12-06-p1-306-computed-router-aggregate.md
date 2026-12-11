# P1.306 computed router weights through CPU expert aggregation

## Scope

Connect the computed normalized router weights from P1.305 to the weighted expert aggregation and validate the composed result against the pinned CPU reference.

## Graph contract and implementation

The first composition attempt correctly failed the aggregate oracle: the model graph scales normalized weights by `expert_weights_scale=8.0` before applying them to expert outputs. P1.234's model-bound validation records this scale and verifies the applied weights bitwise. The integrated harness now verifies the P1.234 evidence hash and its model identity/scale result, checks the pinned `ggml_scale(ctx0, weights, w_scale)` and Inkling metadata-loading source anchors, scales the newly computed normalized values in F32, and passes those applied weights into the existing CPU aggregation operator. The captured tensors remain independent comparison oracles.

## Result

The computed router logits → sigmoid → selection bias → top-k → gather → normalize → scale → weighted aggregation path passes for slots 11, 29 and 41. It validates all 192 selected routes and 55,296 aggregate values. Maximum aggregate error is `3.8286299e-4` against the `0.005` tolerance. Maximum difference between computed applied weights and the captured applied weights is `4.7683716e-7`. Recurrent convolution, state-slice boundaries, chunk/reset replay and captured post-convolution output checks pass; the maximum captured output error is `8.0108643e-5`. The combined runtime shared libraries pass the no-VEX/AVX ISA checks.

## Validation

- `make test-inkling-router-normalize-aggregate INKLING_MODEL=/nas/Temp/llm.asm-models/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` — passed.
- Targeted Ruff and Python byte compilation — passed.
- `make docs-check` and `git diff --check` — passed before the final report/task ledger update; these are rerun before commit.

## Boundary and next step

The raw layer-state inputs feeding the FFN branch remain capture-fed. Given that branch activation, computed top-k, gather, normalization, scaling, IQ3_XXS gate/up projection, SITU, IQ4_NL down projection, weighted aggregation and recurrent convolution/replay are all in the validated CPU operator chain. This is not complete model inference, generation, quality, GPU or performance evidence. Next atomic work: audit the remaining raw FFN state inputs and identify the next source-derived layer boundary.

## Evidence

- [Validation JSON](evidence/2026-12-06-p1-306-validation.json)
- [P1.234 scale evidence](evidence/2026-12-06-p1-234-validation.json)
- [P1.237 aggregate reference](evidence/2026-12-06-p1-237-aggregate.tsv.gz)
- [P1.233 normalization reference](evidence/2026-12-06-p1-233-norm.tsv.gz)
- [CPU aggregation verifier](../../scripts/verify_inkling_c_down_weighted_aggregate.py)
- [Integrated router path](../../scripts/inkling_router_runtime.py)
