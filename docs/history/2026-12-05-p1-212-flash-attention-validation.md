# P1.212 — Fused indexed attention validation

## Result

Captured Q/K/V, mask, zero sink, indexed relative bias and positions, and output at the three layer-11 `GGML_OP_FLASH_ATTN_EXT` visits. An independent dense F64 reference with indexed bias and the explicit zero sink agrees with every captured F32 output.

| State slot | Node | Values | Max absolute error | Mean absolute error |
|---:|---|---:|---:|---:|
| 11 | `node_2021` | 24,576 | 3.8147e-6 | 5.0867e-8 |
| 29 | `node_4609` | 24,576 | 2.1458e-6 | 3.6333e-8 |
| 41 | `node_7714` | 24,576 | 2.3842e-6 | 3.2397e-8 |

Acceptance tolerance is `5e-4`; all visits pass. The reference applies the source-defined scale, indexed bias, mask, stable softmax, sink contribution to the denominator, and V aggregation. Flash parameters were checked (scale `1/sqrt(128)`, no max bias or softcap, F32 precision).

## Provenance and validation

- Pinned source revision: llama.cpp `171527522610996f5f0acf12334e185156ca8f44`.
- Model SHA256: `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`.
- Fixed prompt: `What is 1 + 1?` (8 tokens); CPU-only, `n_gpu_layers=0`, one thread.
- Capture ran on `SWARMONE`, Debian 13, AMD Ryzen 7 5700U (8 cores/16 threads), not either target system.
- Capture implementation: `scripts/reference/inkling_flash_attn_capture.cpp`; independent validator: `scripts/verify_inkling_flash_attn.py`.
- Command: `python3 scripts/verify_inkling_flash_attn.py --model /nas/Temp/llm.asm-models/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf --capture docs/history/evidence/2026-12-05-p1-212-attn-all.tsv.gz --out docs/history/evidence/2026-12-05-p1-212-validation.json`.
- Result: [validation JSON](evidence/2026-12-05-p1-212-validation.json), [captured tensors](evidence/2026-12-05-p1-212-attn-all.tsv.gz), [capture log](evidence/2026-12-05-p1-212-capture.log.gz), [validator output](evidence/2026-12-05-p1-212-validation.txt), and [build record](evidence/2026-12-05-p1-212-build.txt).

## Boundary

This validates the selected fused attention operator on upstream's CPU graph for three visits. It does not establish a complete `llm.asm` Inkling runtime, full generation, adapter behavior, semantic quality, target-system performance, GPU execution, or hybrid scheduling. P0 hardware gates remain unchanged.

## Next task

P1.213 — audit the post-attention layer-11 path after the validated fused output: identify the source operations and callback nodes through the attention output convolution/projection, specify model-backed input/output contracts, and select one bounded next arithmetic check. Do not claim end-to-end inference.
