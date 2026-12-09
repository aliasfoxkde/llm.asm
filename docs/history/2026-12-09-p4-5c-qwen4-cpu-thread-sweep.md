# P4.5c — ISTA Qwen4 CPU thread sweep on T5500

## Result

The T5500 completed a CPU-only three-repeat sweep for 1, 2, 4, 6 and 12 threads using the user's pinned ISTA-DASLab Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS checkpoint. The best measured decode rate was **2.006 tok/s at six threads**. SMT at twelve threads reached 1.889 tok/s and had higher repeat variability. This is a fresh upstream reference; it is not an `llm.asm` Qwen4 execution result or a code speedup.

| Threads | One-token prefill tok/s | 16-token decode tok/s | Decode sample range | Peak sampled process CPU | Peak sampled RSS | Wall time |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.385 | 0.381 | 0.367–0.391 | 101% | 15.31 GiB | 140.691 s |
| 2 | 0.768 | 0.780 | 0.780–0.781 | 201% | 15.31 GiB | 69.870 s |
| 4 | 1.429 | 1.456 | 1.455–1.457 | 400% | 15.29 GiB | 38.299 s |
| 6 | 1.856 | **2.006** | 1.995–2.016 | 600% | 15.29 GiB | 28.425 s |
| 12 | 1.890 | 1.889 | 1.806–1.967 | 1202% | 15.31 GiB | 29.907 s |

One-token prefill throughput is included because `llama-bench` emits the prefill record for this workload; it is not a useful prompt-throughput comparison. `pidstat` sampled process CPU/RSS once per second. CPU percentages above 100% represent concurrent core use; the 12-thread observation was about 12 logical CPUs. The host has six physical X5675 cores and twelve logical CPUs.

## Identity and controls

- Host: T5500, Ubuntu 24.04.5, Xeon X5675; benchmark process affinity limited to logical CPUs 0–11.
- Model shard: 15,537,914,144 bytes; SHA-256 `187f5736fdbb6e5a9446ac3b84f3f161a5c031fb29ebd0d413d62b7ed3d5457d` (previously pinned in P0.19f). Runtime reported the full two-shard model size as 56,487,824,896 bytes.
- Runtime: upstream llama.cpp `1.1.0-dev`, commit `72a780e`; binary SHA-256 `dde7bb1394075cc07db042c5735c8ac8455d04f38f155891e617a748545ff6da`.
- Workload: `-p 1 -n 16 -r 3 -ngl 0`, F16 KV, batch 512, microbatch 128; `CUDA_VISIBLE_DEVICES` was empty, and taskset restricted the process to CPUs 0–11.
- GPU0 remained at 14,889 MiB / 0% with the existing hosted service PID 1164. GPU1 remained at 0 MiB / 0% after the sweep. No GPU process was launched by this run.
- Two failed setup attempts are retained separately: a zero-prompt invocation produced no useful output before timeout, and an initial sampler tracked the timeout wrapper instead of the benchmark child. Both were stopped; the corrected run is the only one summarized above.

## Validation and limits

The evidence verifier reconstructs the manifest from all five raw JSONL results, metadata and `pidstat` captures and checks the pinned model identity, runtime offload setting, and successful exits. Run `make test-p4-5c-qwen4-cpu-thread-sweep` to validate the committed evidence. The benchmark can load and execute this Qwen4 artifact through upstream llama.cpp; `llm.asm` still does not implement end-to-end Qwen4 inference. This run also does not establish GPU0/GPU1 Qwen4 support or clear the P0.7 physical power-path gate.

**Evidence:** [raw captures and manifest](evidence/2026-12-09-p4-5c-qwen4-cpu-thread-sweep/), [AI work record](2026-12-09-ai-work-p4-5c.md), [verifier](../../scripts/verify_qwen4_cpu_thread_sweep.py).
