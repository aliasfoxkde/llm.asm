# P0.19f — Requested Qwen4 GSQ-RCO + Pi-Agent v2 baseline

**Captured:** 2026-12-07 UTC
**Host:** Dell Precision T5500 at `192.168.0.203`
**Status:** exact artifacts verified; upstream CPU baseline and base/adapter request smokes passed. One bounded, eight-layer GPU1 request passed. This is not an `llm.asm` implementation or a quality comparison.

## Target artifacts

The configured `/data/models/qwen4-test` tree and active server used Unsloth UD-Q3_K_XL, not the two repositories requested by the user. Those exact requested files were not present in the model tree or standard Hugging Face cache paths. They were downloaded at immutable revisions into a separate folder. The full sizes, local SHA-256 values and n-gram shard link are in the [artifact validation log](evidence/2026-12-07-qwen4-ista-pi-artifact-validation.txt) and the [machine-readable baseline](evidence/2026-12-07-qwen4-ista-pi-baseline.json).

- Base: ISTA-DASLab `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`, revision `59927ab1c064e8e822557d052bc92023ec7e26c3`.
- Second shard: the same revision's 40.96 GB BF16 n-gram table, linked as `...IQ3_XXS-00002-of-00002.gguf` per the model-card instructions.
- Adapter: James Arslan `Qwen4-35B-A3B-Pi-Agent-v2-LoRA-F16.gguf`, revision `4cff14407f436e697b65262d7918591f6a84996f`.

All three local payload SHA-256 values match Hub metadata. The upstream engine reported `qwen4exp 35B.A3B IQ3_XXS - 3.0625 bpw`, while the publisher's model card lists 3.25 bpw. The file identity is verified, but this difference in bpw accounting remains unresolved and is recorded in the manifest.

## CPU baseline

Upstream llama.cpp source commit `72a780e6a6b5e64aee96379f67765760003d7948` (`b12974`) ran with CUDA hidden, zero GPU layers, six threads pinned to CPUs 0–5, mmap loading, batch 512, ubatch 128 and F16 KV. The actual X5675 has six physical cores / twelve logical CPUs and 94 GiB RAM. The BF16 n-gram table was paired and mapped.

| Workload | Repetitions | Mean ± sample SD |
|---|---:|---:|
| 64-token prefill | 3 | 2.516 ± 0.004 tok/s |
| 16-token decode | 3 | 1.992 ± 0.006 tok/s |

The process used 594% CPU across six workers and peaked at 23.9 GiB RSS. The raw JSONL benchmark and `/usr/bin/time -v` output are in the [CPU benchmark log](evidence/2026-12-07-qwen4-ista-iq3xxs-cpu-benchmark.txt). Both GPUs were hidden from this process. GPU0 remained at its pre-existing 14,855 MiB allocation; GPU1 remained unused.

## Base and adapter request checks

The same prompt, 13 prompt tokens, seed 42, temperature 0 and 32-token output cap were sent three times to the base, then three times with the v2 adapter. Both runs returned the expected initial answer `2`; deterministic base and adapter completions differed. The adapter server's `/lora-adapters` endpoint reported the exact v2 file at scale 1.0. That proves the adapter registered and participated in a request on this runtime; it does not establish task quality. Each answer hit the 32-token limit and continued beyond the requested one-digit answer.

| CPU server run | Median HTTP time | Mean decode rate across requests |
|---|---:|---:|
| Base | 21.225 s | 1.972 tok/s |
| Base + Pi-Agent v2 | 21.749 s | 1.935 tok/s |

Raw responses, timing fields and the adapter registration proof are in the [base request log](evidence/2026-12-07-qwen4-ista-base-smoke.jsonl), [adapter request log](evidence/2026-12-07-qwen4-ista-pi-adapter-smoke.jsonl) and [LoRA load proof](evidence/2026-12-07-qwen4-ista-pi-lora-load-proof.json). The adapter card recommends llama.cpp b12992+, while this existing binary identifies as b12974. The short load/request check passed on b12974; broader adapter correctness still needs evaluation.

## Bounded GPU1 smoke

With the user's authorization, the exclusive `/home/mkinney/LLM/.gpu.lock` was held, `CUDA_VISIBLE_DEVICES=1` hid GPU0, and upstream llama.cpp offloaded eight layers to physical V100 GPU1. One matching 32-token request completed in 18.230 s: 2.538 tok/s prompt processing and 2.365 tok/s decode. The 20 one-second `nvidia-smi dmon` samples peaked at 61 W, 47 °C and 3,085 MiB; no sampled power or thermal violation was reported. GPU1 returned to 0 MiB / 0% utilization, GPU0's allocation remained 14,855 MiB, and the lock was available after cleanup.

See the [GPU1 response](evidence/2026-12-07-qwen4-ista-pi-gpu1-smoke.jsonl), [telemetry](evidence/2026-12-07-qwen4-ista-pi-gpu1-dmon.txt), and [post-cleanup inventory](evidence/2026-12-07-qwen4-ista-pi-gpu1-after.txt). This one short eight-layer request is a functional smoke, not a throughput sweep, optimum profile, sustained test, or multi-GPU test. It does not explain the earlier 188 W sample or identify the PSU/carrier/wiring, so the P0.7 gate remains open for expanded load.

## Scope and remaining gates

- P0.19f acceptance is met for pinned payloads, shard pairing, upstream CPU baseline, base/adapter requests, adapter registration and one bounded GPU1 smoke.
- The measured engine is an external reference only; `llm.asm` still has no Qwen4 loader, Pi-Agent adapter execution or Qwen4 inference path.
- No matched quality dataset, long-context comparison, MTP evaluation, quantization sweep or Qwen4-versus-Inkling/Qwen3 comparison was run. Publisher metrics are not treated as local results.
- The 188 W power sample and physical T5500 PSU/carrier evidence remain unresolved. No sustained or dual-V100 run was performed.
- No assembly/CUDA kernel code changed in this task. Python was used only for artifact acquisition/manifest handling and benchmark tooling; production inference remains in the existing native upstream reference binary.

## Work record

- Repository branch: `planning/inkling-cpu-quant-hybrid-autotune`; start `34f3ceb`; target pin commit `9d577b385f7bcacb0e701535c2009ea2668c4d1d`; this baseline is committed separately after evidence review.
- Skills read/applied: repository `hardware-inventory`, `benchmarking`, `task-execution`, and `docs-maintenance` skills.
- Tools: SSH to the numeric IP, Hugging Face Hub API via curl, `huggingface_hub` for pinned downloads, SHA-256, `nvidia-smi`, `nvidia-smi dmon`, `flock`, `taskset`, upstream `llama-bench` and `llama-server`, `make docs-check`, and Git.
- Documentation checks: `make docs-check` and `git diff --check` passed for the target/task update. The final evidence and task updates are checked again before commit.
- No model files or build products were added to Git.

## Next task

P1.332 — bridge the computed token embedding to the layer-0 attention input and pin the first projection fixture. P0.19b remains blocked on a matched quality protocol and unresolved physical/power evidence.

## P0.19g — OpenAI-compatible tool-call smoke

The exact model and Pi-Agent v2 adapter also completed a CPU-only `/v1/chat/completions` request with `tool_choice=required`. The response had `finish_reason=tool_calls`, named the supplied `add` function, and returned parseable arguments `{"a":1,"b":1}`. On six X5675 threads pinned to CPUs 0–5, this one 200-token prompt and 54-token response measured 2.491 tok/s prompt processing and 1.947 tok/s decode. It validates the chat/template tool-call protocol in upstream llama.cpp; the function was not executed, and this does not validate a `llm.asm` adapter path or agent task completion. The test server exited cleanly; GPU0 remained on the user's server and GPU1 remained idle.

Raw request, response, and validated summary are [here](evidence/2026-12-07-qwen4-ista-pi-tool-request.json), [here](evidence/2026-12-07-qwen4-ista-pi-tool-response.json), and [here](evidence/2026-12-07-qwen4-ista-pi-tool-smoke.json); the [run record](evidence/2026-12-07-qwen4-ista-pi-tool-smoke.txt) records settings and post-run device state.
