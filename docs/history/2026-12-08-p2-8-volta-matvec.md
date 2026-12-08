# P2.8 isolated Volta ternary matvec validation

**Date:** 2026-12-08 UTC.  
**Disposition:** operator correctness passed on T5500 GPU1; production host dispatch and model execution remain unimplemented.

## What was exercised

`scripts/extract_volta_t2q_ptx.py` extracts either canonical `matvec_t2q` (decode) or `matmul_t2q` (batched prefill) from `shared/kernels_t2.ptx.inc` without editing or rewriting instructions, and wraps the selected entry in a standalone PTX 6.0 / `sm_70` module. The extractor fails closed if an entry contains `mma.sync`, `ldmatrix`, or `griddepcontrol`; four deterministic tests cover balanced extraction, missing entries, incompatible instructions, and the canonical prefill entry. Static review confirmed both output modules contain one entry, DP4A operations and warp shuffles, with no forbidden instructions. These are existing ternary operators, not new kernel implementations.

The test-only Python harnesses use the CUDA Driver API and separate deterministic CPU oracles. They construct packed ternary weights, interleaved signed-byte activations and per-block scales, then check accumulation-enabled output. Decode uses 37 output rows at K=2048, so its final work block includes five tail rows. Batched prefill uses 3 input tokens and the same 37 rows/K, checking token and row tails. Both oracles independently compute `(code - 1) * 127`, signed Q8 dot products, and scale products.

## Result

Run on 192.168.0.203 with `CUDA_VISIBLE_DEVICES=1` while holding the shared `~/LLM/.gpu.lock`. Visible ordinal 0 resolved to physical PCI `0000:04:00.0`, Tesla V100-SXM2-16GB, CC7.0. The kernel JIT-loaded, launched, and passed parity:

```text
selected visible device 0: CC7.0 PCI 0000:04:00.0
max_abs_error=0.00012207031; rows=37; K=2048; tail_rows=5
PASS: canonical DP4A matvec matched independent ternary/Q8 oracle
max_abs_error=0.00012207031; tokens=3; rows=37; K=2048; tail_rows=5
PASS: canonical DP4A batched matmul matched independent ternary/Q8 oracle
```

After the run GPU1 was idle at 0 MiB / 0% utilization, 25.92 W and 41°C with its configured 150 W power limit. GPU0 remained at 0% with 14,855 MiB allocated and was not selected. No timing or throughput claim is made; this run validates one operator's JIT and numerical behavior only.

The first isolated invocation stopped during Python import because `asmbin_metadata.py` had not been staged in the temporary fixture directory. It failed before CUDA initialization. After staging that source dependency, the same harness passed.

## Evidence and limits

Raw validation transcript and hashes are in [the evidence folder](evidence/2026-12-08-p2-8-volta-matvec/). The Make targets `gpu-volta-matvec-test` and `gpu-volta-matmul-test` run extraction safety tests, regenerate PTX from the canonical entry and run parity under a shared GPU lock, defaulting to visible device 1. The kernels still are not resolved by `shared/gpu.asm`: the host function table and initialization path remain CC8.0-only, and the project runtime has no supported Qwen4 or Inkling model path. These results do not establish V100 `llm.asm` inference, full Qwen3 execution, quality, or performance.

P2.8 remains open. Its next acceptance item is architecture-selected host symbol resolution with explicit unsupported-operation behavior and deterministic host-side tests, followed by model-backed parity before any support claim. P2.9 remains blocked on that subset and its model/runtime gates.
