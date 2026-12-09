# P1.223 later-pass FFN loop-control validation

## Scope

Validated the loop-control wrapper around the layer-11 cross-layer FFN mix at later state slots 29 and 41 using a pinned upstream llama.cpp CPU reference. This is not an `llm.asm` runtime, full model, or performance result.

## Method and evidence

- Capture source: `scripts/reference/inkling_ffn_control_capture.cpp`; independent verifier: `scripts/verify_inkling_ffn_control_capture.py`.
- Upstream source revision: `171527522610996f5f0acf12334e185156ca8f44`.
- Model SHA-256: `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`.
- The callback selects occurrence four of each `norm-29` and `norm-41`, verifies the expected ADD(SUB, MUL) graph, tanh gates, F32 type and `[2304,8,1,1]` shape, and checks that the mixed state depends on the matching `ffn_inp`.
- Candidate tensors are copied at their evaluation callbacks to avoid ggml backing-buffer reuse.
- At each slot, 18,432 values for mixed state, forget/gain gates, message, both products, subtraction and output were captured. All four computed intermediates/output match explicit F32 arithmetic bitwise. The output differs from the independent F64 formula by at most `3.152e-6`, below `2e-5`.

## Reproduction

See [build and run record](evidence/2026-12-05-p1-223-build.txt). The compressed callback trace and verifier JSON are linked from the phase checklist. Python verifier syntax compilation and repository documentation checks are recorded with the commit.

## Boundary and next work

This validates only the upstream CPU reference loop-control arithmetic at slots 29 and 41. FFN normalization, FFN/MoE execution, full generation, quality, performance, GPU execution, and hybrid scheduling remain unvalidated. Next: P1.224, audit post-control FFN normalization ancestry at slots 11/29/41.
