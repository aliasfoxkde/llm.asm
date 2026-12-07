# Qwen4-35B-A3B target model and implementation readiness

**Status:** source-backed research and T5500 artifact inventory. The user selected Qwen4-35B-A3B as the preferred primary workload. Its expected advantage over Inkling 2 Mini is a hypothesis; no matched quality or speed comparison has been established by this repository.

## Target on T5500

The user-provided T5500 tree `/data/models/qwen4-test` contains multiple Qwen4 quantizations, a multimodal projector, a separate PLE artifact, MTP drafts, configuration/tokenizer files, and prior benchmark results. The active `active/` symlinks resolve to the two shards of `unsloth/Qwen4-35B-A3B-GGUF/UD-Q3_K_XL` at cached Hugging Face revision `85a51187d937d87d799be9a10fa30732ee31432c`:

| File | Bytes |
|---|---:|
| `Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf` | 19,360,743,520 |
| `Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf` | 11,520,258,240 |

The model tree also has `mmproj-F16.gguf` (899,283,200 bytes), a separate BF16 Engram/PLE file (40,960,917,696 bytes), and an MTP Q8_0 file (2,006,805,984 bytes). Their presence does not prove that the active server combines those specific sidecars with the selected shards. The P0.19a inventory recorded local Hugging Face blob IDs and cache ETags but did not hash the 30.9 GB model payloads. P0.19c later computed SHA-256 for both active shards; see the CPU baseline manifest. Sidecar pairing/autoload remains unverified.

The local HF config says `Qwen4MoeForConditionalGeneration` / `qwen4_moe`, with text config `qwen4_moe_text`, 40 layers, hidden size 2048, 256 experts and top-8 routing, plus a vision config. The GGUF-compat config uses `Qwen4ExpForCausalLM` / `qwen4exp`. The active artifact is a community Unsloth dynamic Q3_K_XL quantization, not the official BF16 checkpoint.

## User-selected GSQ-RCO model and Pi-Agent adapter

On 2026-12-07, read-only Hugging Face Hub API requests from the T5500 pinned the exact [ISTA-DASLab model repository](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) and [James Arslan adapter repository](https://huggingface.co/jamesarslan/Qwen4-35B-A3B-Pi-Agent-LoRA):

| Artifact | Repository revision | File | Bytes | SHA-256 |
|---|---|---|---:|---|
| Base model | `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` `59927ab1c064e8e822557d052bc92023ec7e26c3` | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` | 15,537,914,144 | `187f5736fdbb6e5a9446ac3b84f3f161a5c031fb29ebd0d413d62b7ed3d5457d` |
| Shared n-gram table | same revision | `ngram/Qwen4-35B-A3B-ngram-BF16.gguf` | 40,960,917,696 | `7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49` |
| Pi-Agent v2 adapter | `jamesarslan/Qwen4-35B-A3B-Pi-Agent-LoRA` `4cff14407f436e697b65262d7918591f6a84996f` | `Qwen4-35B-A3B-Pi-Agent-v2-LoRA-F16.gguf` | 88,738,080 | `60e8210a52ea7fb179b1a6449bf54a0f45d83e1d7344539887be03f1e584826e` |

The model repository exposes the second GGUF shard as the shared n-gram artifact; its model card instructs users to link that table as `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf`. The card reports the IQ3_XXS variant at 3.25 bpw, 14.03 GB of model weights placed on GPU, and a 76.08 five-task average versus 75.91 for BF16. These are publisher-reported results, not measurements reproduced here. IQ3_XXS is the initial candidate because its reported average is higher and its GPU weight footprint is lower than IQ3_S; a matched local comparison may change that choice.

The adapter repository labels `Qwen4-35B-A3B-Pi-Agent-v2-LoRA-F16.gguf` as its default v2.0 GGUF LoRA. Its card says Qwen4 fused `attn_qkv_gate` weights require block-diagonal fusion and recommends llama.cpp b12992 or newer. T5500's inspected reference binary is llama.cpp `1.1.0-dev`, source commit `72a780e6a6b5e64aee96379f67765760003d7948` (tag description `b12974`). Despite being below the card's stated minimum, this build registered the v2 adapter at scale 1.0 and completed the same three short fixed requests as the base. This verifies a bounded load/execution path, not broad adapter correctness or task quality.

The P0.19a audit inventory listed Unsloth quantizations in `/data/models/qwen4-test`, not this ISTA repository. On 2026-12-07, the exact ISTA/adapter Hugging Face cache directories were absent, and a filename search under `/data/models` found no `GSQ` or `Pi-Agent` GGUF. The requested artifacts were downloaded separately from the active Unsloth model. Their exact sizes/hashes and the second-shard symlink were verified; see the [P0.19f baseline](../history/2026-12-07-qwen4-ista-pi-baseline.md) and its [machine-readable manifest](../history/evidence/2026-12-07-qwen4-ista-pi-baseline.json). This narrows, rather than contradicts, the earlier inventory of a different Qwen4 quantization on the same host.

The model card lists IQ3_XXS at 3.25 bpw and a five-task average of 76.08 versus 75.91 for BF16. The tested llama.cpp build describes the SHA-pinned model as IQ3_XXS at 3.0625 bpw. The payload hash is confirmed, but the two bpw conventions have not been reconciled. The local CPU baseline measured 2.516 ± 0.004 tok/s prefill and 1.992 ± 0.006 tok/s decode; one 8-layer GPU1 adapter smoke peaked at 61 W and 47 °C. These are upstream runtime observations, not `llm.asm` results or quality scores. The prior 188 W reading and missing physical PSU/carrier identification still block expanded or sustained GPU tests.

**Evidence class:** source-verified repository metadata; runtime-observed payload hashes, adapter registration, generation and GPU telemetry; measured upstream CPU/GPU reference throughput. A short arithmetic completion is not semantic quality validation. No matched quality set, long-context run, MTP test or `llm.asm` Qwen4 path has been completed.

## Existing T5500 results

The following values were extracted read-only from pre-existing user files under the T5500 model directory. They are candidate baselines, not runs performed or reproduced by this task. The source/build commit and complete measurement protocol are missing from these result files, and no Inkling or Qwen3 A/B comparison is included.

- The prior two-GPU sweep labels its best 64K-slot result `195.16 aggregate_tps`, with parallel 12, Q3_K_XL active model symlinks, Q4_0 KV cache, no speculation, batch 512/ubatch 128, tensor split `1,1`, and per-device snapshots of 14,097/16,384 MiB and 14,391/16,384 MiB. Its mean latency is 17.69 seconds and the report's `acceptance` field is empty. The throughput label and prompt/timing method are not sufficiently described to treat this as a verified benchmark.
- A one-megacontext run records 7.15 aggregate tokens/s, one slot and 32 GPU layers. It is a distinct workload and not comparable to the 64K/parallel-12 sweep.
- Existing three-repeat fixed-prompt IQ4 runs report median decode rates of 58.87 tokens/s without MTP, 64.40 with MTP-1, and 65.63 with MTP-2. These are different files/configurations from the active Q3_K_XL model and have no complete build manifest in the result rows.
- Existing 100-question MMLU-Pro files record 52/100 for IQ4+MTP-1 and 53/100 for BF16+MTP-1, using dataset revision `b189ec765aa7ed75c8acfea42df31fdae71f97be`, seed `20261205`. A one-point difference on 100 questions is not evidence of parity or superiority, and neither result compares against Inkling.

At 2026-12-06 00:40 UTC, a passive T5500 inventory showed both V100-SXM2 devices at 0 MiB used, 0% utilization, 42 C/40 C. A later passive sample at 01:27:27 UTC showed both devices at 0 MiB and 0% utilization, and the CPU-only run observed zero GPU utilization over 178 samples. No GPU workload was started. P0.7 remains blocked: PSU, carrier, slot wiring, chassis fit and cooling still have not passed the physical safety review.

## Controlled CPU reference (P0.19c)

At 2026-12-06 01:34:45 UTC, upstream llama.cpp `llama-bench` commit `72a780e6a6b5e64aee96379f67765760003d7948` completed a CPU-only run on the T5500 with this active UD-Q3_K_XL model. Both shard payload hashes, binary hash, compiler configuration, exact command, pinned CPU affinity, repeat samples and system metrics are in the [P0.19c manifest](../history/evidence/2026-12-05-qwen4-t5500-cpu-baseline.json). Six threads pinned one per physical core produced 3.830214 tok/s mean prefill for 64 tokens and 2.442576 tok/s mean decode for 16 tokens. Steady pidstat usage averaged 595.24% across those threads; peak RSS was 19,561,940 KiB. This is a warm-cache upstream CPU reference, not an `llm.asm` result. CPU temperature/frequency under load, quality, and sidecar autoload remain unmeasured. GPU1 throughput was measured later as a separate upstream partial-offload reference below. See the [baseline report](../history/2026-12-05-qwen4-t5500-cpu-baseline.md).

At 2026-12-06 03:32–03:41 UTC, upstream llama.cpp on physical GPU1 completed repeated mixed CPU/GPU tests with 8/16/24/30/32 layers offloaded. The best tested point, 32 layers, measured 97.632 tok/s prefill and 8.536 tok/s decode; a 30-layer server smoke returned `2` for a one-digit arithmetic prompt. See the [P0.19d report](../history/2026-12-06-qwen4-t5500-gpu1-baseline.md) and [manifest](../history/evidence/2026-12-06-qwen4-t5500-v100-gpu1-baseline.json). This remains an upstream reference, not an `llm.asm` backend. During the 32-layer test, `nvidia-smi dmon` recorded one 188 W instantaneous reading while current/requested limit reported 150 W. GPU1 is idle now, but no further load is planned until the discrepancy is reconciled. NVIDIA documents that V100 power readings are instantaneous and the power limit activates an algorithm; this repository retains the reported value as unresolved rather than treating the setting as a guaranteed hard ceiling. [NVML power API](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html).

Machine-readable evidence: [read-only audit](../history/evidence/2026-12-05-qwen4-t5500-audit.json). Reproduce the metadata/result extraction with `ssh t5500 python3 - --root /data/models/qwen4-test < scripts/audit_qwen4_t5500.py`. The script excludes raw prompt/completion text and does not read model weights.

## Architecture and implementation implications

The official Qwen4 model card describes a multimodal MoE with about 35B main parameters and about 3B active per token, plus a large per-layer n-gram/PLE table and MTP weights. It uses a repeated hybrid attention design (Gated DeltaNet and Qwen Sparse Attention), 256 routed experts, four residual streams with learned gates, and image/video processing. These features differ substantially from this repository's fixed Qwen3 `.asmbin` loader and Qwen3 forward pass; the source currently names Qwen3 directly in loader, tokenizer, RoPE, bare-metal and PTX paths.

Qwen's public repository describes the hybrid architecture and links local-run formats. Upstream llama.cpp merged Qwen4 model support in PR #33626 (merge commit `74e7f44`) on 2026-12-03. That upstream milestone proves only that a newer llama.cpp tree added its own implementation; it does not provide Qwen4 support to this fork. [Qwen model card](https://huggingface.co/Qwen/Qwen4-35B-A3B), [Qwen4 source repository](https://github.com/QwenLM/Qwen4), [upstream llama.cpp Qwen4 merge](https://github.com/ggml-org/llama.cpp/pull/33626).

The kernel priorities for this target should be derived from profiling its actual graph and data placement:

1. Preserve expert-weight and PLE residency where possible; the PLE table is large and lookups are sparse/random, so placement and batching may dominate shared-memory tiling.
2. Profile QSA indexer scoring, top-k selection, and selected-token gathers separately. Optimize coalescing and reuse only for accesses with demonstrated locality.
3. Fuse recurrent DeltaNet state updates and gated four-stream residual operations where parity and launch/traffic measurements show a benefit.
4. Keep quantized MoE projection kernels architecture-specific; establish baseline and Volta-compatible instructions before considering hand-written SIMD or tiling changes.
5. Measure MTP as a separate serving configuration. The historical speed difference is not enough to select a default until output quality, acceptance rate, target workload and complete build provenance are pinned.

These are research priorities, not implemented features or measured optimizations. No CUDA kernel or GPU execution path was changed here.

## Target selection and acceptance

Treat Qwen4 as the primary candidate for future support and matched evaluation per the user's explicit preference. Keep Qwen3 as the current validated `llm.asm` CPU baseline and Inkling as a pinned upstream reference/workstream until their task records are complete. Do not assert that Qwen4 beats Inkling on every intelligence, speed, memory, latency, or quality measure. Compare the same hardware, quantization, tokenizer/template, context, prompt/output lengths, concurrency, reasoning mode and draft settings; report both quality and resource use.

The requested ISTA IQ3_XXS + BF16 n-gram + Pi-Agent v2 combination now has pinned payload hashes and an upstream CPU reference baseline plus one bounded eight-layer GPU1 request. The separate active Unsloth quantization remains under P0.19c/d. P0.19f does not complete a long-context baseline or quality comparison. Sustained/expanded T5500 GPU load remains gated by the 188 W discrepancy and physical PSU/carrier evidence. MTP/mmproj pairing and a matched generation/quality protocol are still unverified. RTX work remains behind P0.10 and the repository lock.
