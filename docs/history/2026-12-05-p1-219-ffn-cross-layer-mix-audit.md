# P1.219 — FFN cross-layer mix callback audit

## Result

At graph indices and state slots 11, 29, and 41, the model-backed pinned CPU context exposes four `norm-{index}` RMS_NORM callbacks. The callback names and shapes alone cannot distinguish the FFN normalization from the three Q/K/V input normalizations. The tracer records the callback source graph and checks its ancestry against the same visit's `ffn_inp` callback pointer. Occurrences 1–3 do not depend on `ffn_inp`; occurrence 4 does, uniquely at every visit.

The fourth callback's `src[0]` is therefore the post-mix tensor entering FFN normalization. Its observed type is F32 and shape `[2304,8,1,1]`; the source op is RESHAPE at slot 11 and ADD at slots 29/41. This establishes a model-backed capture point, but does not validate the mix arithmetic or the identity of internal mix operands.

Pinned source shows `mix_stack` RMS-normalizes each block state and concatenates the stack. `mix` appends the current state, applies learned `ffn_res_query` scores, softmaxes with scale `1/sqrt(n_embd)`, and uses a weighted matrix operation to produce the mixed state. The result is reshaped and passed into `build_norm` (source excerpt linked below).

## Provenance and validation

- Pinned llama.cpp revision: `171527522610996f5f0acf12334e185156ca8f44`.
- Model SHA256: `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`.
- Prompt: `What is 1 + 1?` (8 tokens), CPU-only, one thread, zero GPU layers.
- Capture host: SWARMONE Debian 13, AMD Ryzen 7 5700U; not either target.
- Capture source: `scripts/reference/inkling_ffn_mix_audit.cpp`; verifier: `scripts/verify_inkling_ffn_mix_audit.py`.
- Evidence: [validation JSON](evidence/2026-12-05-p1-219-validation.json), [compressed callback trace](evidence/2026-12-05-p1-219-mix-audit.tsv.gz), [capture log](evidence/2026-12-05-p1-219-capture.log.gz), [build/run provenance](evidence/2026-12-05-p1-219-build.txt), and [pinned source excerpt](evidence/2026-12-05-p1-219-source.txt).
- Validation command passed against the compressed trace and the hash-checked GGUF model.

## Boundary

This validates callback lineage and identifies the post-mix capture point only. No mix output values, RMS-normalized stack, learned query values, softmax, FFN normalization, MoE, end-to-end runtime, generation, adapter execution, semantic quality, target benchmark, GPU, or hybrid behavior is validated. GPU gates remain unchanged.

## Next task

P1.220 — audit graph ancestry from the identified mix output back through the two matrix operations, softmax, concatenated normalized states, and `ffn_res_query`; map exact graph nodes and tensor types/shapes to a bounded capture plan. Do not claim arithmetic correctness in that audit. A subsequent task should capture the inputs/output and validate the mix composition independently.
