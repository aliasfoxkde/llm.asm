# AI-assisted work record — P2.8/P2.9 Volta host route

- **Date/time:** 2026-12-08; exact UTC time not captured.
- **Task IDs:** P2.8, P2.9; P0.19b CPU pilot monitored but not modified.
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`.
- **Start commit:** `28a945593cf7eb69d593792c7b88374749911678`.
- **Implementation commit:** `2759723` (pushed). Raw evidence artifacts were force-added in a follow-up because repository-wide `*.log` and `*.bin` ignore rules otherwise omitted them.
- **Agent/runtime:** Codex API session; exact model version unavailable.
- **Skills:** `benchmarking`, `hardware-inventory`, `docs-maintenance`, and `task-execution` under `.agents/skills/`; instructions read during this work.
- **Tools:** shell via `functions.exec` (`rg`, `sed`, `make`, `nasm`, `ld`, `objdump`, `sha256sum`, Python/NumPy); SSH/SCP to T5500 by IP `192.168.0.203`; `nvidia-smi`, `lscpu`, `sensors`, `taskset`, `flock`, `/usr/bin/time`; CUDA Driver API module-load tests via `scripts/test_volta_module.py`. No subagents or external web calls were used in this implementation pass; prior P2.8 primary-source research remains linked from the phase checklist.
- **Scope:** build an isolated sm_70 production module/host selection, fix X5675 host ISA incompatibilities, and establish bounded Qwen3 GPU1 execution and parity.
- **Files/artifacts:** `Makefile`, `shared/gpu.asm`, `scripts/build_volta_ptx.py`, `scripts/test_build_volta_ptx.py`, `scripts/test_volta_module.py`; [GPU guide](../../01-qwen3-inference/GPU.md); [P2.9 report](2026-12-08-p2-9-volta-model.md); [raw evidence](evidence/2026-12-08-p2-9-volta-model/); phase task, roadmap, current state, capability matrix and baseline knowledge.
- **Tests:** `make test-volta-ptx-extraction` passed (5 extractor tests, 3 module-builder tests); local NASM assembly of all Volta host objects passed; module JIT on physical V100 GPU1 resolved 23 unique host exports; remote `ld` link passed; Qwen3-0.6B Q8_0 model inference passed at context 256 and 2048; T5500 SAFE_CPU CPU/GPU logits comparison passed (151,936 elements; cosine 1.0, max absolute `3.0040741e-05`, RMSE `6.0033513e-06`, top-1 same, KL `1.8569484e-12`); five fixed GPU runs completed.
- **Measurements:** provisional median 568.40 tok/s prefill / 483.78 tok/s decode at context 256; GPU1 peak 138.7 W, 983 MiB and 48°C. Raw data and manifest linked above.
- **Decisions:** retain the normal CC8+ binary unchanged; ship the CC7 path as a separate `gpu-volta` target with PTX 6.0/`sm_70`, `SAFE_CPU=1`, `NO_TC_ATTN`, and `NO_MMA3`; route host scalar setup through SSE2/safe RoPE on X5675. Do not enable broad support claims from one model/workload.
- **Evidence class:** source-verified, test-verified, runtime-observed, and measured.
- **Limitations/blockers:** measured GPU runs shared SMT physical cores with the active P0.19b pilot, so repeat throughput after that pilot ends. The T5500 source fixture had no NASM; objects were assembled locally and linked remotely. This is Qwen3 Q8_0 only; Qwen4/Inkling, ternary full-model, KV variants, long-context quality, sustained stress, RTX runtime, and multi-GPU remain unvalidated/gated. Local final link could not find `libcuda.so.1`; remote NASM was unavailable.
- **Next task:** P2.13 — repeat the Volta model baseline and run supported-path regressions after P0.19b releases the SMT-shared cores; continue P0.19b.2 in parallel without touching GPU0.
