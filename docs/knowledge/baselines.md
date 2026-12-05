# Historical performance baselines

These are existing repository-reported comparison points. They are **not** results from the two newly identified target systems unless explicitly stated. Re-run under the new benchmark protocol before using them to claim present-day performance.

## 2026-11-29 — Ternary-Bonsai-1.7B GPU

**Reported system:** RTX 5060 Laptop GPU, 8GB, sm_120, WSL2. Weights: Ternary-Bonsai-1.7B. Comparison: llama.cpp PrismML prism-b12232.

| Metric | llm.asm GPU | llama.cpp |
|---|---:|---:|
| Decode, short context | ~345 tok/s | 286 tok/s |
| Decode at 1,500-token context | ~275 tok/s | 242 tok/s |
| Prefill, 512-token prompt | ~12,200 tok/s | 8,942 tok/s |
| Prefill, 4,096-token prompt | ~8,100 tok/s | Not recorded |
| wikitext-2 PPL, 20×512 | 20.0709 | 20.0751 (PQ2_0); F16 reference 20.0816 |

Reported KV memory at 4K context: FP32 0.94GB, FP16 0.47GB, INT8 0.24GB. These are measurements for that model/build and should not be generalized without recalculation.

## 2026-12-01 — GPU sampling

Reported on RTX 5060 Laptop GPU with INT8 KV:

| Workload | CPU sampling | GPU sampling |
|---|---:|---:|
| Short context | 287 tok/s | 357 tok/s |
| 2.3K-token context | 251 tok/s | 309 tok/s |

The commit notes report bit-exact token/RNG parity across the tested cases and existing regression tests passing. Refer to [the implementation commit](https://github.com/aliasfoxkde/llm.asm/commit/88871065d1d1812e75abb78925495ccf4693890c) for details. Revalidate on newer builds and hardware.

## Earlier CPU Q8 baseline

The root README historically recorded Qwen3-0.6B Q8_0 decode on AMD EPYC 7642, with a 40-thread FAST_Q8=1 result of approximately 125.86 tok/s (peak reported 126.81), versus llama.cpp approximately 105.08 tok/s in that benchmark. This is a separate system and workload; it is not evidence of AVX2 performance on the i5-13600K or SSE4.2 performance on the X5675.

## Provenance and usage

The above values were transcribed from repository README/roadmap/commit records during the documentation restructuring on 2026-12-03. The original task's raw run manifests may not all be present in this repository.

Do not use these values as current baselines for Phase P0. Each target system must produce a fresh manifest containing model/file hashes, commit, binary hash, driver/toolchain, inputs, output tokens, warm-up, repetitions, quality results, thermals and raw logs. Update this file only with dated results whose evidence is linked.


## Separate llama.cpp fork — external comparative context (reported 2026-12-04)

The following figures were supplied by the user from a different project/session. They are **not llm.asm baselines or implementation results**.

| Platform | Configuration | Reported aggregate |
|---|---|---:|
| Dell T5500, 2× V100 16GB | Local llama.cpp | ~200 tok/s |
| Modal H100 | c8 concurrency | >1,050 tok/s |
| Modal H200 | c8 concurrency | ~1,340 tok/s |
| Modal RTX PRO 6000 | Same cloud comparison | Lower than H100/H200 |

Cloud prefill was reported as ~29k; exact metric, unit and workload manifest are pending. The source manifests (model, quantization, commit/build flags, prompt/output sizes, timing, provider configuration and raw logs) have not yet been attached. See [cross-project benchmark context](../research/2026-12-04-cross-project-benchmark-context.md).

The user's expectation that Fedora's single RTX 5060 Ti 16GB may approach the T5500 dual-V100 aggregate is a hypothesis to test, not a baseline. Do not add it as a baseline until identical workloads and quality checks have been run on both systems.
