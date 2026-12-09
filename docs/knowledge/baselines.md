# Historical performance baselines

## 2026-12-09 — T5500 Inkling IQ3_S upstream CPU repeated reference

Three cache-disabled CPU-only requests through upstream llama.cpp ran on six X5675 threads with the pinned ISTA IQ3_S model and a 28-token arithmetic prompt. All returned `2` with normal stop and 51 completion tokens. Median prefill/decode were 1.326/1.148 tok/s (prefill range 1.317–1.328; decode 1.144–1.173). The server process reached 587% median / 592% maximum CPU utilization and 11.35 GiB peak RSS. Both GPUs remained at 0%/0 MiB; the GPU0 hosted service allocation was unchanged. This is a short upstream reference, not an `llm.asm` model route or quality claim. The outer runner returned 1 during telemetry-sampler cleanup after all three requests and server shutdown succeeded.

Evidence: [report](../history/2026-12-09-inkling-cpu-repeat.md) and [raw manifest/logs](../history/evidence/2026-12-09-inkling-cpu-repeat/manifest.json).

## 2026-12-09 — T5500 Inkling IQ3_S upstream GPU1 repeated decode

Three identical pinned Inkling IQ3_S requests ran through upstream llama.cpp on the UUID-selected T5500 V100 GPU1. Each generated the answer `2`, stopped normally and emitted 52 tokens. Median decode throughput was 56.20 tok/s (55.54–56.50). The second and third requests reused 24 prompt KV tokens, so only one uncached prefill value is available and no repeated prefill rate is claimed. GPU1 peaked at 10,529 MiB, 95%, 53°C and 149.98 W under the configured 150 W limit, then returned to 0 MiB after cooldown. The hosted GPU0 server remained allocated and untouched. This is an upstream reference only; `llm.asm` still has no Inkling model inference route.

Evidence: [report](../history/2026-12-09-inkling-gpu1-repeat.md) and [raw manifest/logs](../history/evidence/2026-12-09-inkling-gpu1-repeat/manifest.json).

## 2026-12-08 — Qwen3 short workload microprofiles on T5500

At runtime source commit `698fb32` (no inference-source file differences from workspace commit `0924421`), Qwen3-0.6B Q8_0 produced three-repeat CPU and V100 GPU1 measurements for one general-chat response, one tiny Python function, and one arithmetic prompt. The official `.asmbin` SHA-256 is `20b8484b445c7632ae8f054131fa5e90bddd06700693aaed854c94f9910d1fd8`. General chat measured 4.61/3.04 tok/s prefill/decode on five X5675 threads and 557.70/396.38 tok/s on one-thread Volta GPU1. The coding microtask measured 4.66/3.38 CPU and 559.05/451.43 GPU1. The fixed 32-token arithmetic probe measured 4.71/3.62 CPU and 559.82/483.12 GPU1, but its answer was cut off before completion. A separate 128-token arithmetic response generated 112 tokens and answered correctly (`60 km/h`) with byte-identical CPU/GPU output; that longer probe measured 4.71/3.58 CPU and 517.34/460.84 GPU1. All repeated stdout results matched across backends. GPU1 sampled 132 W peak, 47°C, 74% SM and 1,039 MiB framebuffer against its configured 150 W cap, then returned to 0 MiB. The existing GPU0 server was untouched. These short Qwen3 microtasks do not establish batch/concurrent service, long-context, broad quality, Qwen4, or Inkling performance.

Evidence: [report](../history/2026-12-08-p5-7b-qwen3-workload-microprofiles.md), [machine manifest and raw captures](../history/evidence/2026-12-08-p5-7b-qwen3-concise/), and [initial fixed-budget prompts](../history/evidence/2026-12-08-p5-7b-qwen3-workloads/).

A separate synthetic long-context probe on the same V100 GPU1 repeated token ID `14324` 1,024 times at context 2,048, generating one token. Three runs measured median 516.85 tok/s prefill (515.43–517.52), 2.34 s wall time and 734,068 KiB peak RSS. Sampled maxima were 147 W and 54°C; GPU1 returned to 0 MiB after 10 seconds. This does not compare CPU performance or model useful natural-language long-context processing. [Manifest and raw logs](../history/evidence/2026-12-08-p5-7b-qwen3-long-context/).

Two independent one-thread CPU CLI requests on physical X5675 cores 2 and 3 completed a short coding prompt in a median 43.77 s concurrently versus 86.92 s when serialized, yielding 0.640 vs 0.322 aggregate output tokens/s (1.99×) across three repeat pairs. Each request still took roughly 43.5–43.8 s and outputs matched exactly. This is a process-level CPU concurrency observation, not server batching or a multi-session service feature. [Manifest and raw logs](../history/evidence/2026-12-08-p5-7b-qwen3-concurrency/).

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

## 2026-12-07 — Inkling layer-4 expert FFN CPU slice

Native C/NASM composition baseline for the pinned Inkling-2-Mini-GSQ-RCO-IQ3_S fixture, model SHA-256 `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`, source revision `171527522610996f5f0acf12334e185156ca8f44`, and P1.437 commit `f9f8629`. The benchmark processes eight captured positions and 64 routes through layer 4, not complete model inference or generated tokens.

| Host | CPU | Median chain latency (MAD) | Routes/s | Graph positions/s | One-core utilization | Peak RSS |
|---|---|---:|---:|---:|---:|---:|
| SWARMONE | AMD Ryzen 7 5700U, 8C/16T | 3.5171 s (21.44 ms) | 18.20 | 2.275 | 99.98% | 98,804 KiB |
| T5500 | Intel Xeon X5675, 6C/12T | 2.7974 s (2.03 ms) | 22.88 | 2.860 | 99.83% | 98,944 KiB |

Both use one worker pinned to CPU0, 3 warm-ups and 11 measured iterations. Gate/up is the dominant stage at 3.161 s on SWARMONE and 2.410 s on T5500. Maximum output errors are `2.86103e-6` and `1.43051e-6` in SiTU; other checked stages are exact. SWARMONE's pre-run load average was 10.21 on 16 logical CPUs versus 0.23 on T5500, and the systems are different platforms; do not interpret these as a general CPU ranking. No GPU computation occurred. T5500 V100s both reported 0% utilization; GPU0 held 14,855 MiB, GPU1 was free. CPU temperature telemetry was unavailable; observed CPU0 frequency values are pre-run snapshots only.

Evidence and raw data: [report](../history/2026-12-07-p1-437-layer4-moe-cpu-baseline.md), [SWARMONE manifest](../history/evidence/2026-12-07-p1-437-swarmone-manifest.json), [T5500 manifest](../history/evidence/2026-12-07-p1-437-t5500-manifest.json), [SWARMONE samples](../history/evidence/2026-12-07-p1-437-swarmone-raw.csv), [T5500 samples](../history/evidence/2026-12-07-p1-437-t5500-raw.csv), and [parity comparison](../history/evidence/2026-12-07-p1-437-parity.json).

## Provenance and usage

The above values were transcribed from repository README/roadmap/commit records during the documentation restructuring on 2026-12-03. The original task's raw run manifests may not all be present in this repository.

Do not use these values as current baselines for Phase P0. Each target system must produce a fresh manifest containing model/file hashes, commit, binary hash, driver/toolchain, inputs, output tokens, warm-up, repetitions, quality results, thermals and raw logs. Update this file only with dated results whose evidence is linked.

## 2026-12-04 — P0 target build and correctness baseline

On Fedora 44 / Core i5-13600K at repository baseline `520a531b57537cefbc41c352c49edc10a0329147`, the unchanged CPU inference executable built with GCC 16.2.1/NASM 3.02/ld 2.46.1; SHA-256 `d1481dad6cb33e397c438d8d5ccdbf6b079b63a66ae852a9c86f9cd52bb09207`. The pure-assembly math/SIMD checks passed. A CPU-only architecture suite against a pinned Qwen3 tokenizer fixture is recorded separately; this is a correctness check, not a performance measurement. GPU binary linking succeeded, but runtime testing was blocked by existing GPU occupancy. T5500 runtime/build and model fixture limitations are listed in the [P0 report](../history/2026-12-04-p0-source-hardware-model-baseline.md).

Evidence: [CPU build](../history/evidence/2026-12-04-fedora-p0-cpu-build.txt), [math suite](../history/evidence/2026-12-04-fedora-p0-cpu-test-math.txt), [architecture suite](../history/evidence/2026-12-04-fedora-p0-cpu-arch-test-retry.txt), [GPU build](../history/evidence/2026-12-04-fedora-p0-gpu-build.txt). No throughput or quality benchmark on Inkling was run, and these results must not be described as such.

## 2026-12-04 — Fedora Qwen3-0.6B Q8 CPU fixture baseline

At source commit `97b2e542a6f38766bd078931f07d356d9c11e45f`, the Fedora CPU binary (`d1481dad6cb33e397c438d8d5ccdbf6b079b63a66ae852a9c86f9cd52bb09207`) was run with Qwen3-0.6B Q8_0 revision `c1899de289a04d12100db370d81485cdf75e47ca`, `.asmbin` SHA-256 `20b8484b445c7632ae8f054131fa5e90bddd06700693aaed854c94f9910d1fd8`, and its pinned tokenizer. The 16 server-response tests, four deterministic token goldens, 27 KV snapshot checks, pure-assembly math suite, and 470-case corrupted-file loader suite passed. A negative test confirmed the snapshot harness fails when a required model is absent; `regress.py` was corrected to pass the model to both CPU and GPU snapshot slots and reject empty snapshot summaries.

The official pinned WikiText-2 raw test split produced a one-chunk preliminary PPL of `12.2721 ± 2.6910` over 255 scored tokens (512-token context; 38 seconds). Three 32-token decode smoke runs at `nice -n 19`, two threads, CPUs 0–3 reported `25.90`, `38.60`, and `36.85 tok/s` (median `36.85`, range `25.90–38.60`); contemporaneous host load was material, so this is a noisy smoke baseline, not a stable performance claim. Full multi-chunk quality measurement, Inkling quality, T5500 CPU execution, and GPU runtime remain unverified/gated. Do not compare this result to the unrelated historical EPYC or RTX measurements above.

Evidence: [machine-readable CPU baseline](../history/evidence/2026-12-04-fedora-qwen3-06b-baseline-manifest.json), [model/dataset hashes and PPL](../history/evidence/2026-12-04-fedora-qwen3-06b-wikitext-ppl.txt), [decode runs](../history/evidence/2026-12-04-fedora-qwen3-06b-decode-smoke.txt), [server suite](../history/evidence/2026-12-04-fedora-qwen3-06b-server-tests.txt), [combined regression](../history/evidence/2026-12-04-fedora-qwen3-06b-combined-regress.txt), [loader fuzz](../history/evidence/2026-12-04-fedora-qwen3-06b-loader-fuzz.txt), [pinned corpus provenance](../history/evidence/2026-12-04-fedora-wikitext-parquet-fetch.txt).

## 2026-12-04 — T5500 Inkling IQ3_S upstream CPU reference

Official llama.cpp v1.1.0 at pinned source commit `171527522610996f5f0acf12334e185156ca8f44` loaded the pinned Inkling2Loop IQ3_S GGUF (`f0da1097633dd7c2f5733e4077cff861be122245`, SHA-256 `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`) on the actual Xeon X5675. Release build used SSE4.2 and disabled AVX, AVX2, FMA, F16C, CUDA and Vulkan. With one CPU thread, 16 prompt tokens, four generated tokens, no warmup and three repetitions, prompt throughput was 0.237982/0.240204/0.240172 tok/s (median 0.240172); decode was 0.227422/0.227824/0.227655 tok/s (median 0.227655). Peak RSS was 11,329,172 KiB, wall time 254.80 s, and no swap was used. Both V100s remained at 0%/0 MiB. This is a short upstream reference-runtime benchmark with synthetic benchmark tokens, not `llm.asm` support, semantic quality, adapter validation, or a GPU result.

Evidence: [P0.11a report](../history/2026-12-04-p0-11-inkling-reference-baseline.md), [machine-readable manifest](../history/evidence/2026-12-04-t5500-inkling-reference-baseline.json), [raw rows](../history/evidence/2026-12-04-t5500-inkling-bench-runs.jsonl), [build flags and binary hashes](../history/evidence/2026-12-04-t5500-inkling-build-runtime.txt).

## 2026-12-04 — T5500 Inkling base/Pi-LoRA deterministic top-k fixture

The same pinned llama.cpp CPU-only reference on the T5500 captured top-16 logits for the pinned IQ3_S model and the Pi-LoRA adapter using the exact prompt `What is 1 + 1?`. Both variants tokenized to `[1775, 149884, 220, 16, 196986, 220, 16, 30]` and greedily selected `[220, 17, 196976]` for the three recorded decode positions. Base and adapter outputs were each byte-identical across an independent repeat. The adapter was applied to the quantized IQ3_S conversion, not the original full-precision checkpoint. This is a small deterministic correctness oracle, not an Inkling quality evaluation or `llm.asm` support result.

Evidence: [P0.11c report](../history/2026-12-04-p0-11c-inkling-reference-fixtures.md), [machine-readable manifest](../history/evidence/2026-12-04-t5500-inkling-logits-fixtures.json), [base fixture](../history/evidence/2026-12-04-t5500-inkling-base-topk.tsv), [adapter fixture](../history/evidence/2026-12-04-t5500-inkling-pi-adapter-topk.tsv), [fixture source](../../scripts/reference/inkling_logits_fixture.cpp).


## 2026-12-04 — T5500 X5675 SAFE_CPU Qwen3 Q8 baseline

At source commit `3b8ca52ba92fdcce609276d661a3aca0cae9fd11`, the audited SAFE_CPU scalar backend ran Qwen3-0.6B Q8_0 on the actual Dell T5500 Xeon X5675. The fixed 128-token prompt / 32-token greedy decode measured medians of 0.77, 2.73, 3.72 and 5.96 tok/s at 1, 4, 6 and 12 threads. Same-commit Fedora AVX2 at one thread measured 21.08 tok/s median (17.83–21.12). All measured runs shared the same output token hash. One-prompt prefill logits had cosine 0.9992345668, RMSE 0.16199907 and top-1 match. Thermal sampling observed 23–58 °C. See the [P1.5e2 report](../history/2026-12-04-p1-5e2-t5500-baseline.md) and its linked machine-readable artifacts. This is Q8 backend parity on a fixed-token workload; it does not establish Inkling, adapter, Q4, task-level quality, or GPU support. Fedora shared-host variance is substantial; do not use this single comparison to select defaults.

## 2026-12-05 — Fedora current-head Qwen3 Q8 CPU baseline

At clean source commit `e2b266ccfe551657a450a3e635b273d325996047`, the current CPU binary (SHA256 `49558d3bedd3b2bdaf58c6f757b7f0a6c789ff16bf0d46d3d61eadb16f5e2867`) ran the pinned Qwen3-0.6B Q8_0 model (SHA256 `20b8484b445c7632ae8f054131fa5e90bddd06700693aaed854c94f9910d1fd8`) on Fedora 44 / i5-13600K. Fixed three-token input, greedy 32-token output, two threads, CPUs 0–3, nice 19, one warmup and five repetitions produced median decode 34.16 tok/s (28.35–37.18) and median prefill 36.26 tok/s (34.14–36.54), with identical output-token hashes and maximum RSS 638,828 KiB. Shared-host load was material, so this is a reproducibility baseline rather than a stable performance claim. The model-backed server response suite passed 16/16 using explicit model/tokenizer paths. This is not Inkling inference or quality evidence; no GPU was used. Do not compare throughput to earlier runs without matching host conditions.

Evidence: [P1.126 report](../history/2026-12-05-p1-126-fedora-cpu-baseline.md), [machine-readable run](../history/evidence/2026-12-05-fedora-qwen3-cpu-benchmark.json), [server regression](../history/evidence/2026-12-05-p1-126-server-tests.txt).

The same current-head binary scored 1,020 tokens from four 512-token chunks of pinned WikiText-2 raw-v1 at PPL `18.7969 ± 2.0518` (two CPU threads, 188 seconds). Dataset parquet and reconstructed-text hashes match the pinned source evidence. This is a short regression screen; the prior P1.13 Q8 score used another exported Q8 artifact, so no numeric quality comparison is valid. See the [P1.127 report](../history/2026-12-05-p1-127-fedora-qwen3-ppl.md) and [raw output](../history/evidence/2026-12-05-p1-127-fedora-qwen3-ppl.txt).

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

## 2026-12-07 — SSSE3 IQ2_XXS×Q8_K layer-4 CPU A/B

Using the same eight-position/64-route P1.437 bundle, seven warmed interleaved scalar/SSSE3 pairs per host show gate/up median latency decreasing from `3.2110 s` to `0.2524 s` on SWARMONE (92.14%) and from `2.4070 s` to `0.2866 s` on the T5500 (88.09%). Full-chain medians decrease from `3.5691 s` to `0.6290 s` (82.38%) and `2.7960 s` to `0.6757 s` (75.83%). One worker was pinned to CPU0; measured utilization was 99.99%/99.99% on SWARMONE and 99.96%/99.96% on T5500 (scalar/SSSE3). Every sample passed the captured-chain parity threshold. These are CPU operator measurements, not model generation throughput or a general cross-system speed comparison.

Evidence: [P1.438 report](../history/2026-12-07-p1-438-ssse3-iq2-xxs.md), [SWARMONE manifest and samples](../history/evidence/2026-12-07-p1-438-swarmone.json), and [T5500 manifest and samples](../history/evidence/2026-12-07-p1-438-t5500.json).

## 2026-12-08 — T5500 V100 GPU1 Qwen3-0.6B Volta baseline (provisional)

The isolated `gpu-volta` PTX6.0/`sm_70` build ran pinned Qwen3-0.6B Q8_0 on physical V100 GPU1 (CC7.0, PCI `0000:04:00.0`, driver 580.196.07), with GPU0 invisible to the process. The model is the official Qwen3-0.6B revision `c1899de289a04d12100db370d81485cdf75e47ca`, `.asmbin` v2 SHA-256 `20b8484b445c7632ae8f054131fa5e90bddd06700693aaed854c94f9910d1fd8`. Five repeated runs used the same 22 prompt tokens, greedy eight-token output, context 256, one host inference thread and single-request concurrency. Median prefill was 568.40 tok/s (546.94–569.49); median decode was 483.78 tok/s (464.01–484.69). Same-host CPU/GPU logits had cosine 1.0, max absolute error `3.01e-05`, RMSE `6.00e-06`, identical top-1 and KL `1.86e-12`. Sampled GPU1 peak was 138.7 W, 983 MiB and 48°C under the configured 150 W limit; it returned to 0 MiB after each run. GPU0 remained at 14,855 MiB/0%.

These numbers are provisional: the T5500 CPU pilot ran on CPU0–5 while benchmark affinity was CPU6–11, which are SMT siblings on the same six physical cores. A separate context-2048 smoke passed at 507.02 tok/s prefill and 456.63 tok/s decode but is not a repeated baseline. This supports only bounded experimental Qwen3 Q8_0 execution; it does not establish Qwen4/Inkling, ternary full-model, KV8/KV16, sustained or multi-GPU support. Repeat after the CPU pilot completes and the host is quiet.

### Synthetic mapped-host table reads — T5500 V100 GPU1

At 2026-12-09, three current-branch quiet-host runs compared direct mapped reads with CPU gather plus synchronous H2D for deterministic synthetic hot (64 KiB), sequential (2 MiB) and random (8 MiB) patterns. Median-of-run-medians were respectively 299.867/351.811/351.209 µs direct and 660.741/680.747/775.920 µs staged; exact XOR parity passed all nine pattern/run pairs. GPU1 peak sampled power was 47.83 W and post-run usage returned to zero. This is a synthetic microbenchmark, not a model trace, end-to-end baseline, or production policy selection. RTX comparison remains gated by P0.10.

Evidence: [P3.6b.1 report](../history/2026-12-09-p3-6b-t5500-quiet-repeat.md), [machine manifest and raw evidence](../history/evidence/2026-12-09-p3-6b-t5500-quiet/).

Evidence: [P2.9 report](../history/2026-12-08-p2-9-volta-model.md), [raw logs, telemetry, model hash and logits](../history/evidence/2026-12-08-p2-9-volta-model/), and [capability matrix](gpu-kernel-capability.md).
