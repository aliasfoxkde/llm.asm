# P1.60 Fedora CPU baseline availability gate

- **Date/time:** 2026-12-04 19:03 CDT
- **Status:** blocked; no new benchmark run.
- **Target:** Fedora 44, Intel Core i5-13600K, 20 logical CPUs, one NUMA node, 32 GiB RAM.
- The Fedora target is reachable and current hardware/process state was queried read-only. It reported load averages 3.09/5.39/5.02 and 14.9 GiB available memory. The RTX 5060 Ti was at 100% utilization, 15,015/16,311 MiB allocated, 70°C and 137.09/180 W. `basalt` held 14,820 MiB and `llama-server` held 128 MiB. This work started no GPU task and did not interact with those processes.
- The target has no `llm.asm` checkout at the known path, no `build/asm-llm`, and no matching `models/qwen3-0.6b-q8_0.asmbin`. The only model file found in the standard model directory was an unrelated Qwen3 embedding GGUF. The available custom Inkling Strata artifact is also not the pinned Qwen3 baseline.
- A fresh CPU benchmark could not be reproduced with the matching model/executable. The existing same-day [Fedora CPU manifest](evidence/2026-12-04-fedora-qwen3-06b-baseline-manifest.json) remains the review reference: 2 threads, 3 short decode runs, 36.85 tok/s median, 25.9–38.6 tok/s spread, explicitly noisy under shared host load.
- The [T5500 upstream Inkling CPU baseline](2026-12-04-p0-11-inkling-reference-baseline.md) is a separate upstream runtime result. It is not an `llm.asm` Inkling baseline. P0.7 still blocks V100 load testing; P0.10's RTX gate remains closed.

## Unblock

Restore the exact pinned Qwen3 Q8 `.asmbin`, tokenizer, and `llm.asm` binary/build on Fedora. Then rerun the declared CPU-only workload with current host state, build hash, affinity, warm-up policy and repeated measurements recorded. Do not use the busy RTX.

See the [raw live capture](evidence/2026-12-04-p1-60-fedora-live-gate.txt) and [machine-readable gate record](evidence/2026-12-04-p1-60-fedora-baseline-gate.json).
