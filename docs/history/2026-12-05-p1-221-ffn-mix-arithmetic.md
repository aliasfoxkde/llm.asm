# P1.221 — Layer-11 FFN mix score/softmax and weighted output

## Result

Captured the F32 normalized state stack `[2304,3,8,1]`, learned query `blk.11.ffn_res_query.weight` `[2304,1,1,1]`, the score matmul node buffer, softmax probabilities `[3,1,8,1]`, and weighted output `[1,2304,8,1]` for graph index/state slot 11.

An independent NumPy F64 reference forms the query dot products from the captured stack/query, applies the pinned source's `1/sqrt(2304)` score scale in stable softmax, then computes the weighted state sum. All 24 probability values match within `3.48e-8` (tolerance `2e-6`), with maximum softmax sum-to-one error `5.96e-8`. All 18,432 weighted output values match within `1.67e-6` (tolerance `2e-4`).

The score matmul output and softmax input share the same data pointer. By the time the selected callback reads both tensors, the score buffer contains the in-place softmax result; its captured values are exactly the probabilities. Therefore the raw pre-softmax score tensor was not directly observed. The independent reference does compute scores from the captured F32 stack/query, but validation is against the resulting probabilities and weighted output.

## Provenance and validation

- Pinned llama.cpp revision: `171527522610996f5f0acf12334e185156ca8f44`.
- Model SHA256: `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`.
- Prompt: `What is 1 + 1?` (8 tokens), CPU-only, one thread, zero GPU layers.
- Capture host: SWARMONE Debian 13, AMD Ryzen 7 5700U; not either target.
- Capture source: `scripts/reference/inkling_ffn_mix_capture.cpp`; verifier: `scripts/verify_inkling_ffn_mix_capture.py`.
- Evidence: [validation JSON](evidence/2026-12-05-p1-221-validation.json), [compressed tensor capture](evidence/2026-12-05-p1-221-mix.tsv.gz), [capture log](evidence/2026-12-05-p1-221-capture.log.gz), [build/run provenance](evidence/2026-12-05-p1-221-build.txt), and [pinned source excerpt](evidence/2026-12-05-p1-221-source.txt).
- The verifier passed on the compressed trace and hash-checked model.

## Boundary

This validates the probability result and weighted output for the first core visit, conditioned on the captured normalized stack/query. RMS stack construction, direct raw score values, loop control at slots 29/41, other visits, FFN normalization/MoE, end-to-end runtime, generation, adapter execution, semantic quality, target performance, GPU, and hybrid behavior remain unvalidated.

## Next task

P1.222 — capture the source block states feeding the normalized stack and independently validate the per-state RMS normalization and concatenation at graph index 11. Keep the existing score/softmax/mix validation as the downstream boundary.
