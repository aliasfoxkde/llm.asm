# P1.152 Scalar relative-bias attention and sink oracles

- **Date:** 2026-12-05
- **Result:** fixed synthetic one-head/three-key attention traces pass for scaled QK scores, relative-bias projection, learned sink subtraction, key/sink softmax weights and value aggregation.
- **Sources:** llama.cpp commit `171527522610996f5f0acf12334e185156ca8f44`: [`inkling2.cpp` relative bias and sink construction](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/inkling2.cpp#L342-L380), [`llama-graph.cpp` attention build](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/llama-graph.cpp#L3140-L3290), and [`ops.cpp` F32 softmax sink denominator](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/ggml/src/ggml-cpu/ops.cpp#L5940-L6040).
- **Implementation:** a scalar one-head reference and JSON fixture record Q/K/V vectors, relative query/bias, sink logit, every intermediate score, key/sink weights and output. An independent compiled C transcription agrees with all fixture values.
- **Validation:** five tests pass, covering fixture parity, key-plus-sink normalization, invalid shapes, mutation rejection and independent compiled-C agreement. Python compilation, `make docs-check` and `git diff --check` pass. See [test output](evidence/2026-12-05-p1-152-attention-tests.txt) and [docs check](evidence/2026-12-05-p1-152-docs-check.txt).
- **Boundary:** synthetic post-projection vectors only. This is not an upstream intermediate capture or full attention-graph check; it excludes Q/K clipping, rotary/position construction, KV-cache behavior, multiple heads and full model execution. Stage D remains incomplete.
- **Next:** P1.153 — source-backed scalar sigmoid top-k routing and expert-weight normalization fixture.

## Correction recorded during P1.155

The first version subtracted the learned sink from each key bias and also used that learned value as the extra softmax sink logit. Pinned `inkling2.cpp` subtracts the learned sink from the relative-bias table and then passes a zero-valued sink tensor to softmax. P1.155's composition exposed the mismatch. The implementation, C transcription and expected weights/output were corrected accordingly; the extra sink is now zero after learned-sink subtraction. The corrected fixture passes the independent C test.
