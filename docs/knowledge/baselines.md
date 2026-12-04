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

## 2026-12-04 — P0 target build and correctness baseline

On Fedora 44 / Core i5-13600K at repository baseline `520a531b57537cefbc41c352c49edc10a0329147`, the unchanged CPU inference executable built with GCC 16.2.1/NASM 3.02/ld 2.46.1; SHA-256 `d1481dad6cb33e397c438d8d5ccdbf6b079b63a66ae852a9c86f9cd52bb09207`. The pure-assembly math/SIMD checks passed. A CPU-only architecture suite against a pinned Qwen3 tokenizer fixture is recorded separately; this is a correctness check, not a performance measurement. GPU binary linking succeeded, but runtime testing was blocked by existing GPU occupancy. T5500 runtime/build and model fixture limitations are listed in the [P0 report](../history/2026-12-04-p0-source-hardware-model-baseline.md).

Evidence: [CPU build](../history/evidence/2026-12-04-fedora-p0-cpu-build.txt), [math suite](../history/evidence/2026-12-04-fedora-p0-cpu-test-math.txt), [architecture suite](../history/evidence/2026-12-04-fedora-p0-cpu-arch-test-retry.txt), [GPU build](../history/evidence/2026-12-04-fedora-p0-gpu-build.txt). No throughput or quality benchmark on Inkling was run, and these results must not be described as such.
