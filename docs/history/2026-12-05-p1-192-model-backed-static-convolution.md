# P1.192 — Model-backed static convolution/state validation

**Date:** 2026-12-05  
**Status:** Complete for the captured layer 0 static FFN post-convolution use.

## Result

Added a callback fixture against the repository's pinned llama.cpp build to capture `blk.0.ffn_post_conv.weight`'s `SSM_CONV` input history, eight current tokens, F32 filter and raw convolution output from the fixed prompt `What is 1 + 1?`. The call used the CPU backend (`n_gpu_layers=0`) and one thread. The exact upstream source checkout is commit `171527522610996f5f0acf12334e185156ca8f44`; no files in that checkout were changed.

The verifier validates the 704-record catalog, resolves layer 0/pass 0 to state slot 0, derives the FFN convolution channel offset 4352 and capacity from pinned metadata, and hashes the full source GGUF before reading the bounded 36,864-byte filter range. Captured filter bytes match the GGUF range exactly. It initializes the P1.190 state owner with the pinned 48-slot geometry, applies the P1.191 scalar operator across 2,304 channels/eight tokens, compares residual-scaled outputs against upstream's captured static SSM_CONV output, and checks the updated recurrent history against the sequence tail. Maximum absolute error is `1.1920928955078125e-7` at tolerance `1e-5`.

Negative tests reject tensor shape drift, malformed/missing/duplicate trace fields and a wrong visit/state-slot binding. The scalar shared library passes the no-AVX audit. See the [machine-readable result](evidence/2026-12-05-p1-192-validation.json), [compressed raw trace](evidence/2026-12-05-p1-192-static-convolution-trace.tsv.gz), [runtime log](evidence/2026-12-05-p1-192-upstream-capture.txt), [build/provenance record](evidence/2026-12-05-p1-192-capture-build.txt), and [negative test output](evidence/2026-12-05-p1-192-verifier-tests.txt).

## Boundary

This validates one static convolution inside an upstream prompt-prefill graph. It does not implement or validate the complete Inkling graph, dynamic attention convolution, KV storage, adapter application, token generation, output quality or performance. P1.193 covers a model-backed dynamic full-attention convolution. GPU and hybrid gates remain closed.
