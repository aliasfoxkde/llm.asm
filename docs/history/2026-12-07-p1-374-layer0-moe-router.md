# P1.374 — Layer-0 MoE router capture

Captured the fixed eight-token layer-0 router on the pinned upstream T5500 CPU path. The trace includes the normalized router input, 128-expert logits, sigmoid probabilities, biased selection scores, top-eight expert IDs, and selected weights. Prompt positions are explicit 0–7; visit and cache slot are 0.

The validator checks the exact Inkling and MoE source identities and the trace/model/capture identities. It confirms all F32 values are finite, sigmoid probabilities against a stable scalar logistic reference (maximum absolute error below `1e-6`), top-k IDs against the captured selection scores for all eight tokens, and selected weights against unbiased sigmoid probabilities gathered at those IDs (bitwise exact). It records 128 candidate experts and 8 selected experts per token. The biased selection scores matter: source adds `ffn_exp_probs_b` for selection, while the later weight gather reads the unbiased probabilities.

- [Compressed trace](evidence/2026-12-07-p1-374-moe-router.tsv.gz), raw SHA-256 `35b37f000da5867085adb7560784bf141fe0cdf524ddcbd9b1f0697ea0b19df5`.
- [Validation JSON](evidence/2026-12-07-p1-374-validation.json) and [T5500 state](evidence/2026-12-07-p1-374-t5500-state.json).
- Reproduction target: `make test-inkling-layer0-moe-router` on a host with the pinned upstream build and model.

The C++ tracer compiled with GCC 13.3 and `-O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror`. The run used CPU0 affinity, one inference thread, one batch thread, `n_gpu_layers=0` and empty `CUDA_VISIBLE_DEVICES`. After capture, both GPUs showed 0% utilization; GPU0 retained 14,855 MiB and GPU1 0 MiB.

**Scope:** router decisions and probability gather only for the fixed prompt and initial cache state. Expert matrix operations, complete FFN output, full-model generation and performance remain unvalidated.

**Next atomic work:** P1.375 — capture and validate selected-expert gate/up projections, SITU activation, down projection and MoE combine before the FFN post-convolution.
