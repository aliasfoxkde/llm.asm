# P1.220 — FFN cross-layer mix graph ancestry

## Result

Extended the P1.219 model-backed capture from the unique post-mix norm input to its full source ancestry at graph indices/state slots 11, 29, and 41. The graph trace contains descriptors and source edges only; it does not serialize tensor values.

All visits contain the same core mix chain: score `MUL_MAT` → `SOFT_MAX` → weighted-state `MUL_MAT`. The normalized-state concat has F32 shape `[2304,3,8,1]`; the score probabilities have F32 shape `[3,1,8,1]`; the repeated learned query has shape `[2304,1,8,1]` and is sourced from `blk.11.ffn_res_query.weight` (`[2304,1,1,1]`) in every visit. The final weighted state tensor is `[3,2304,8,1]` before the output matmul.

At visit 11, the mix result is reshaped directly into FFN normalization. At visits 29 and 41, the loop control path wraps the reshaped mix result in `SUB` and `ADD` operations before normalization. The control path matches the pinned `control` source. This wrapper is outside the mix arithmetic and must be included in later validation of those visits.

## Provenance and validation

- Pinned llama.cpp revision: `171527522610996f5f0acf12334e185156ca8f44`.
- Model SHA256: `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`.
- Prompt: `What is 1 + 1?` (8 tokens), CPU-only, one thread, zero GPU layers.
- Capture host: SWARMONE Debian 13, AMD Ryzen 7 5700U; not either target.
- Capture source: `scripts/reference/inkling_ffn_mix_graph_audit.cpp`; verifier: `scripts/verify_inkling_ffn_mix_graph_audit.py`.
- Evidence: [validation JSON](evidence/2026-12-05-p1-220-validation.json), [compressed graph descriptors and edges](evidence/2026-12-05-p1-220-graph.tsv.gz), [capture log](evidence/2026-12-05-p1-220-capture.log.gz), [build/run provenance](evidence/2026-12-05-p1-220-build.txt), and [pinned source excerpt](evidence/2026-12-05-p1-220-source.txt).
- The verifier passed against the compressed graph trace and hash-checked model. It checks all node IDs/edges, operator order, tensor shapes, model query identity and control wrappers.

## Boundary

Graph ancestry and tensor contracts only. No state normalization values, score values, softmax values, weighted mix arithmetic, control arithmetic, FFN normalization/MoE, end-to-end runtime, generation, adapter execution, quality, target performance, GPU, or hybrid behavior is validated.

## Next task

P1.221 — capture the normalized state stack, learned query, score matmul, softmax probabilities, and weighted mix output for graph index 11; independently recompute score, softmax, and weighted-state output from the captured normalized stack/query. Keep RMS stack construction and the loop control path outside this task's claim.
