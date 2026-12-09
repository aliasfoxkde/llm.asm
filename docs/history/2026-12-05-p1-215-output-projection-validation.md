# P1.215 — Layer-11 Q8_0 attention output projection

## Result

Captured the post-gate input and `blk.11.attn_output.weight` output for all eight prompt positions at loop slots 11, 29, and 41. The model tensor is Q8_0 (GGML type 8), shape `[2304,3072]`, with 7,520,256 payload bytes. An independent reference decoded the stored Q8_0 weight and quantized each F32 activation row to Q8_0 before performing an F64 dense matrix multiplication.

| Slot | Output values | Maximum absolute error | Mean absolute error |
|---:|---:|---:|---:|
| 11 | 18,432 | 3.7183e-7 | 1.0720e-8 |
| 29 | 18,432 | 4.5866e-7 | 9.9169e-9 |
| 41 | 18,432 | 5.0857e-7 | 1.2062e-8 |

All pass the `2e-5` tolerance. For every visit, the projection input and captured gated-attention tensor are bitwise identical. The model hash and projection payload hash are recorded in the validation JSON.

## Provenance and validation

- Pinned llama.cpp source: `171527522610996f5f0acf12334e185156ca8f44`.
- Model SHA256: `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`.
- Prompt: `What is 1 + 1?` (8 tokens), CPU-only, one thread, zero GPU layers.
- Capture host: `SWARMONE`, Debian 13, AMD Ryzen 7 5700U; not either target.
- Capture: `scripts/reference/inkling_attn_output_projection_capture.cpp`; independent verifier: `scripts/verify_inkling_attn_output_projection.py`.
- See [validation JSON](evidence/2026-12-05-p1-215-validation.json), [raw capture](evidence/2026-12-05-p1-215-output-projection.tsv.gz), [capture log](evidence/2026-12-05-p1-215-capture.log.gz), and [build/run record](evidence/2026-12-05-p1-215-build.txt).

## Boundary

This validates the attention output projection for three layer-11 visits. It does not validate its recurrent convolution composition, full `llm.asm` Inkling inference, generation, adapter behavior, semantic quality, target performance, GPU execution, or hybrid scheduling.

## Next task

P1.216 — compare these three projection outputs to the exact `attn_post_conv` inputs in P1.202, then verify the already captured recurrent convolution outputs and state-tail transitions against P1.202/P1.203's validated state harness. Keep full runtime claims closed.
