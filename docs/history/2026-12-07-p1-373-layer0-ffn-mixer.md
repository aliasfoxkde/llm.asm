# P1.373 — Layer-0 FFN residual mixer capture

The pinned model builds layer-0 FFN input by mixing the saved block input and `attn_out` with `blk.0.ffn_res_query.weight`, reshaping the result to `[2304, 8]`, then applying the learned FFN RMSNorm. A strict-warning C++ tracer captured the six requested stages from one fixed prompt on T5500 CPU0, using one inference thread, one batch thread, `n_gpu_layers=0`, and empty `CUDA_VISIBLE_DEVICES`.

The validator confirms pinned source, model, capture source, binary, revision, positions, visit and slot identities. Mixer scores `[2,1,8,1]`, normalized state stack `[2304,2,8,1]`, repeated query `[2304,1,8,1]`, mixed output `[1,2304,8,1]`, reshape `[2304,8,1,1]`, and FFN norm output `[2304,1,8,1]` are finite F32 tensors. The repeated query is bitwise equal across tokens; the reshape preserves the mixed output's element sequence bitwise.

- [Compressed capture](evidence/2026-12-07-p1-373-ffn-mix.tsv.gz), raw trace SHA-256 `26c7aaa2ffe01bebfafb3676ba5463849d17e0f66184e392437e84b1f4df5471`.
- [Validation JSON](evidence/2026-12-07-p1-373-validation.json) and [T5500 state](evidence/2026-12-07-p1-373-t5500-state.json).
- Reproduction target: `make test-inkling-layer0-ffn-mix` on a host with the pinned upstream build and model.

The first compile attempt linked an older llama.cpp library that did not recognize this architecture. An isolated build of pinned revision `171527522610996f5f0acf12334e185156ca8f44` fixed the mismatch; the capture source then compiled under GCC 13.3 with `-Wall -Wextra -Wpedantic -Werror` and completed successfully.

**Scope:** fixed eight-token prompt and initial cache state, graph capture and structural/finite validation. No independent numerical mixer oracle, expert routing validation, full-model generation or performance benchmark is claimed. GPU0 remained allocated to the existing user process; GPU1 remained idle.

**Next atomic work:** P1.374 — capture MoE routing through selected expert weights before expert matrix operations.
