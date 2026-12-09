# P1.222 layer-11 FFN mix state stack validation

## Scope

Validated the three RMS-normalized source states and their concatenation at graph/state slot 11 for the pinned Inkling 2 Mini GSQ-RCO IQ3_S model. This is a CPU-only upstream reference capture, not an `llm.asm` runtime implementation or performance result.

## Method and evidence

- Capture source: `scripts/reference/inkling_ffn_stack_capture.cpp`; independent verifier: `scripts/verify_inkling_ffn_stack_capture.py`.
- Pinned upstream source revision: `171527522610996f5f0acf12334e185156ca8f44`.
- Model SHA-256: `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`.
- For each of three 18,432-element F32 states, the verifier computes RMS normalization in NumPy F64 with epsilon `1e-6`. Maximum absolute errors were `1.76e-6`, `8.93e-7`, and `1.66e-6`, all below `5e-4`.
- The 55,296-element concatenated tensor equals the three normalized states in source order bitwise. The current raw state equals the P1.218 residual output bitwise, and the normalized stack equals the P1.221 downstream capture bitwise.
- Execution-time snapshots are taken at each candidate tensor's callback. A first experiment that read all tensors only at the enclosing mix callback failed because ggml reused backing buffers; this capture now preserves values when each tensor is evaluated.

## Commands

```sh
g++ -O2 -std=c++17 -w -Ibuild/p1-165-upstream/include -Ibuild/p1-165-upstream/ggml/include scripts/reference/inkling_ffn_stack_capture.cpp -Lbuild/p1-165-upstream-build/bin -Wl,-rpath,$PWD/build/p1-165-upstream-build/bin -lllama -lggml -lggml-cpu -lggml-base -o build/inkling_ffn_stack_capture
build/inkling_ffn_stack_capture /nas/Temp/llm.asm-models/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf /tmp/p1-222-stack.tsv
python3 scripts/verify_inkling_ffn_stack_capture.py --model /nas/Temp/llm.asm-models/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf --trace /tmp/p1-222-stack.tsv --residual-trace docs/history/evidence/2026-12-05-p1-218-residual.tsv.gz --mix-trace docs/history/evidence/2026-12-05-p1-221-mix.tsv.gz --out docs/history/evidence/2026-12-05-p1-222-validation.json
```

## Boundary and next work

This closes only the layer-11 RMS normalization and stack construction. It does not validate later loop-control selection, subsequent visits, FFN/MoE, full Inkling inference, quality, performance, or GPU support. Next: P1.223, trace and independently validate the loop-control wrapper around the mix output at state slots 29 and 41, without extending claims to FFN/MoE.
