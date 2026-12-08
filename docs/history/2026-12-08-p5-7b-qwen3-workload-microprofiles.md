# P5.7b.1 — Qwen3 CPU and V100 workload microprofiles

## Scope and result

Measured the supported Qwen3-0.6B Q8_0 runtime on the T5500 X5675 CPU and physical V100 GPU1 for three small workload classes: direct chat, one-line Python coding, and arithmetic reasoning. Each 32-token throughput probe was repeated three times per backend. CPU/GPU outputs were byte-identical and repeat-stable. A separate longer reasoning check (128-token cap, 112 generated tokens) completed the calculation and returned the same correct answer on both backends. This is a bounded profile-data slice, not full acceptance of P5.7b.

The runtime artifacts were built from `698fb32`. A source diff from the workspace commit `0924421` shows no changed tracked `.c`, `.h`, `.asm`, `.inc`, `.ptx`, `.cu`, `.cpp` or `.S` files; subsequent changes were tooling/documentation. Model hash is `20b8484b445c7632ae8f054131fa5e90bddd06700693aaed854c94f9910d1fd8`.

## Repeated fixed-budget results

Context was 512, sampling greedy (`temperature=0`, seed 42), maximum output 32 tokens, concurrency one. CPU ran with five threads pinned to CPUs 6–11. GPU ran with one host thread, the exclusive `/home/mkinney/LLM/.gpu.lock`, and only V100 GPU1 UUID `GPU-027a17b6-6c89-5218-6011-b90f4980362d` visible to CUDA.

The command shape was `taskset -c 6-11 env -u CUDA_VISIBLE_DEVICES asm-llm-safe -m qwen3-0.6b-q8_0.asmbin -t 5 -c 512 -n 32 --temp 0 --seed 42 -p PROMPT` for CPU, and the same options with `asm-llm-gpu-volta -t 1` under `flock -xn /home/mkinney/LLM/.gpu.lock` and `CUDA_VISIBLE_DEVICES=GPU-027a17b6-6c89-5218-6011-b90f4980362d` for GPU1. Each repetition ran under `/usr/bin/time -v`; the raw per-run argv results are preserved in the evidence directories.

| Workload | Backend | Prefill tok/s median (range) | Decode tok/s median (range) | Process wall median | Peak RSS | Process CPU |
|---|---|---:|---:|---:|---:|---:|
| General chat, 24 prompt / 6 output tokens | X5675 CPU, 5 threads | 4.61 (4.51–4.65) | 3.04 (3.03–3.04) | 6.87 s | 622 MiB | 477–479% |
| General chat | V100 GPU1 | 557.70 (537.30–560.30) | 396.38 (382.11–397.86) | 0.41 s | 717 MiB | 85–86% |
| Coding, 27 prompt / 14 output tokens | X5675 CPU, 5 threads | 4.66 (4.65–4.68) | 3.38 (3.37–3.38) | 9.65 s | 624 MiB | 479–480% |
| Coding | V100 GPU1 | 559.05 (557.44–559.14) | 451.43 (449.69–451.49) | 0.42 s | 717 MiB | 83–85% |
| Arithmetic reasoning, 35 prompt / 32 output tokens | X5675 CPU, 5 threads | 4.71 (4.65–4.72) | 3.62 (3.55–3.63) | 16.01 s | 631 MiB | 480–481% |
| Arithmetic reasoning | V100 GPU1 | 559.82 (559.44–562.18) | 483.12 (482.55–483.30) | 0.46 s | 717 MiB | 84–87% |

The 32-token reasoning answer is truncated before it converts `1.333... km/min` to the requested `80 km/h`; its throughput result is valid only for the fixed 32-token budget, and the useful-answer quality check fails at that budget. The 128-token follow-up generated 112 tokens, completed the answer `60 km/h` for a separate `90 km / 1.5 h` prompt, and had exact output parity between CPU and GPU1. It measured 4.71/3.58 prefill/decode tok/s on CPU and 517.34/460.84 tok/s on GPU1; elapsed time was 39.11 s and 0.66 s, respectively. A too-short multiple-choice attempt and the incomplete 32/64-token outputs remain preserved as failures in raw evidence.

GPU1 telemetry sampled 98 one-second rows during the concise profile window: 132 W peak sampled power against the configured 150 W limit, 47°C maximum, 74% SM utilization, 27% memory utilization and 1,039 MiB framebuffer use. GPU1 returned to 0 MiB. Before/after snapshots recorded the existing GPU0 server at 14,889 MiB, 0% utilization and roughly 44.5 W; GPU0 was not exposed to or changed by the tests. The old P0.7 188 W observation remains unresolved; this bounded run does not clear stress or dual-GPU gates.

## Synthetic long-context prefill follow-up

Three additional GPU1 runs used 1,024 repetitions of token ID `14324`, context 2,048 and one generated token. Prefill rates were 516.85, 517.52 and 515.43 tok/s (median 516.85), with 2.33–2.34 s process wall time and about 734 MiB peak RSS. All runs exited 0 and emitted token ID `38297`. This repeats the route at a larger prompt and context, but synthetic repeated tokens are not representative natural language, and there is no matched CPU long-context result or quality claim.

During this follow-up GPU1 telemetry sampled 147 W peak / 54°C / 99% SM / 50% memory utilization / 1,375 MiB framebuffer against the configured 150 W limit. After a 10-second cooldown it returned to 0 MiB / 0% / 43°C / 25.46 W. GPU0 remained at its hosted 14,889 MiB allocation. This does not explain the earlier 188 W sample or clear stress/dual-GPU gates. The [long-context manifest and raw captures](evidence/2026-12-08-p5-7b-qwen3-long-context/) preserve the test.

## Two-request CPU concurrency probe

Three matched trials compared two serial one-thread Qwen3 CLI requests with the same two requests launched at once on separate physical X5675 cores (logical CPUs 2 and 3). Each request processed the same 27-token prompt and emitted the same complete 14-token `square(n)` function. Every output was byte-identical across serial/concurrent mode and repetitions.

| Mode | Two-request pair wall time | Aggregate output rate | Per-request wall time | Process CPU |
|---|---:|---:|---:|---:|
| Serial | median 86.922 s (86.905–87.064) | 0.322 output tok/s | median 43.455 s | ~99% each, sequential |
| Concurrent, two physical cores | median 43.769 s (43.764–43.774) | 0.640 output tok/s | median 43.760 s | ~99% each, concurrent |

Two CLI processes achieved 1.986× aggregate output throughput over serial for this small request while per-request completion time stayed close to one-request latency. This is not a server scheduler/batched-prefill feature, and it does not establish scaling beyond two processes. The capture used the SAFE_CPU binary, Qwen3 model hash above, context 512, greedy sampling and one inference thread per process. GPU0 remained on its pre-existing service allocation and both GPUs stayed at 0 MiB; host server CPU was 6.1% before and after. See the [concurrency manifest and raw outputs/timing](evidence/2026-12-08-p5-7b-qwen3-concurrency/).

## Limits

- The evidence applies only to Qwen3-0.6B Q8_0, the pinned binaries/model and these short prompts. It does not validate Qwen4 or Inkling in llm.asm.
- CPU concurrency evidence covers two independent CLI processes only; service batching/scheduling and GPU concurrency remain unmeasured. The long-context evidence is synthetic GPU1 prefill only and lacks natural-text prompts, a CPU comparison and quality checks. The complete requested profile classes (especially batch and broad research/reasoning quality) remain open.
- The coding check is a single trivial function and the arithmetic check is one small deterministic calculation; no broad quality claim follows.
- Tokenizer revision is not separately recorded in the existing model fingerprint, so this report does not claim an independent tokenizer artifact identity.

## Evidence

- Machine-readable [manifest](evidence/2026-12-08-p5-7b-qwen3-concise/manifest.json)
- Repeated prompts, stdout/stderr and `/usr/bin/time -v` logs: [concise probes](evidence/2026-12-08-p5-7b-qwen3-concise/)
- Initial longer prompts and matching performance captures: [fixed-budget probes](evidence/2026-12-08-p5-7b-qwen3-workloads/)
- Existing current-source model/binary identity and hardware details: [P2.13h manifest](evidence/2026-12-08-p2-13h-t5500-current-source/manifest.json)

## Validation

- `make test-p5-7b-workload-evidence`: seven checks pass for artifact hashes, workload/concurrency exit statuses, repeat/cross-backend output stability, the 112-token arithmetic quality result, synthetic long-prefill repeats and GPU cleanup/power telemetry.
- Evidence checks: [test implementation](../../scripts/test_p5_7b_workload_evidence.py).
- The raw files preserve the failed short-answer probes, including the incorrect/incomplete arithmetic output under a 32-token budget; they are not used as a broad quality pass.
