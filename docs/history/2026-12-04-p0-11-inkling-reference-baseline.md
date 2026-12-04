# P0.11a — T5500 Inkling upstream CPU reference baseline

- **Date/time:** 2026-12-04, 21:56–22:02 UTC
- **Task IDs:** P0.11a (reference-runtime baseline); P0.11 remains blocked for project/full-target coverage
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Start commit:** `fc69876`
- **End commit:** baseline evidence commit to be recorded in the final handoff
- **Agent/runtime:** Codex CLI client; exact model/runtime identifier unknown. DOC.6 records the client version check.
- **Skills:** repository `hardware-inventory`, `benchmarking`, `task-execution`, and `docs-maintenance` were read and applied.
- **Scope:** determine whether a pinned upstream reference runtime can load and run the pinned Inkling GGUF on the actual X5675 without touching GPU execution or changing `llm.asm` runtime support.
- **Tools:** SSH to T5500 `192.168.0.203`; `git`, CMake build outputs, `llama-bench`, `sha256sum`, `lscpu`, `free`, `sensors`, `nvidia-smi`, `ldd`, `/usr/bin/time`; SCP to retain evidence. The local agent host is not the measured target.
- **Result:** official `ggml-org/llama.cpp` v1.1.0 commit `171527522610996f5f0acf12334e185156ca8f44` recognized `inkling2_loop`, loaded the official pinned IQ3_S model and completed a bounded three-repetition CPU prefill/decode benchmark on the T5500. Build was Release/GNU 13.3 with SSE4.2 enabled; AVX, AVX2, FMA, F16C, CUDA and Vulkan disabled. The model SHA matched the pinned manifest.
- **Measurements:** one thread, zero GPU layers, 16 prompt tokens, four generated tokens, no warmup, three repetitions. Prefill median 0.240172 tok/s (samples 0.237982–0.240204); decode median 0.227655 tok/s (0.227422–0.227824). Wall time 254.80 seconds; peak RSS 11,329,172 KiB; no swap. The measured run had both V100s at 0% utilization and 0 MiB allocated. Core temperatures were 28–35°C before and 32–40°C after. See the [machine-readable manifest](evidence/2026-12-04-t5500-inkling-reference-baseline.json), [raw benchmark rows](evidence/2026-12-04-t5500-inkling-bench-runs.jsonl), [resource report](evidence/2026-12-04-t5500-inkling-bench-time.txt), and [build/runtime evidence](evidence/2026-12-04-t5500-inkling-build-runtime.txt).
- **Tests:** upstream build succeeded; `llama-bench` returned exit 0 for all six records (three prompt and three decode samples); downloaded model hash matched; `llm.asm` documentation checks run after edits (see final commit record).
- **Files/artifacts:** evidence under `docs/history/evidence/2026-12-04-t5500-inkling-*`; baseline reference added to `docs/knowledge/baselines.md`; P0.11a acceptance and remaining blockers updated in `docs/tasks/phase-0-source-hardware-model-baseline.md`.
- **Evidence class:** source-pinned, runtime-observed and measured on actual T5500 hardware.
- **Limitations/blockers:** this verifies only the external llama.cpp reference implementation. It does not demonstrate `llm.asm` Inkling support, adapter loading, semantic quality, a full regression suite, Fedora Inkling execution, RTX runtime, or V100 execution. P0.7 and P0.10 remain closed safety/occupancy gates. This short fixed synthetic benchmark is not a user-facing throughput claim.
- **Next task:** P0.11b — add/validate an `llm.asm` Inkling runtime compatibility path only after exact architecture/state semantics and model-quality acceptance are specified; preserve P0.7/P0.10 gates for any GPU work.
