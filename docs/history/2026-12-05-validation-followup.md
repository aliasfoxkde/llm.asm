# 2026-12-05 validation follow-up

- **Repository:** `aliasfoxkde/llm.asm`, branch `planning/inkling-cpu-quant-hybrid-autotune`.
- **Current workspace:** `SWARMONE`, Debian 13 kernel 6.12.107, AMD Ryzen 7 5700U (16 logical CPUs, AVX2), not either designated benchmark target.
- **Deterministic Python suite:** 262 tests passed when excluding the CUDA PTX integration module and model-backed HTTP server integration module.
- **Unfiltered suite:** 266 tests ran; three environment errors. `test_ptx` cannot import `libcuda.so.1` in this workspace. Two server test classes cannot start because `tokenizer.json` is not present at the configured path; the startup log is retained. These errors do not establish failures in the CUDA target or model-backed server on their intended hosts.
- **GGUF coverage:** P1.112–P1.118 bounded actual reader checks passed for 57 BF16, 478 F32, 21 Q4_K, 29 Q5_K, 29 Q6_K, 18 IQ4_NL and one IQ3_S tensor in the IQ3_XXS artifact, matching direct or standalone evidence.
- **Supported model baseline:** the latest recorded controlled project baseline remains the P1.60 Fedora Qwen3-0.6B Q8 CPU run at commit `6c5f289`: median decode 24.22 tok/s and prefill 28.09 tok/s, with shared-host contention. It is not an Inkling baseline and does not represent the current source commit.
- **Fresh target gate:** the Fedora RTX was 100% utilized with 15,015/16,311 MiB used in two lock-held passive samples. T5500 SSH remains unreachable (`No route to host`). No new target benchmark was safe to run.
- **Model/runtime status:** IQ3_S and IQ3_XXS tensor reader parity is complete except Q2_0 (3 and 6 tensors respectively). `llm.asm` still has no Inkling2Loop conversion/inference or LoRA application path; upstream reference behavior is not a project runtime claim.
- **GPU status:** P0.7 V100 physical integration is unresolved; P0.10 RTX idle gate is closed. No GPU inference, Volta test, or hybrid scheduling ran.

## Evidence

- [Filtered 262-test result](evidence/2026-12-05-python-suite-cpu-filtered.txt)
- [Unfiltered 266-test result and environment errors](evidence/2026-12-05-python-suite-unfiltered.txt)
- [Server startup error](evidence/2026-12-05-server-test-startup-error.txt)
- [Latest P1.60 Qwen3 baseline](2026-12-04-p1-60-fedora-baseline-gate.md)
- [P1.119 quantization and architecture gate](2026-12-04-p1-119-q2-0-architecture-gate.md)
- [P2.3 passive GPU gate refresh](2026-12-05-p2-3-gate-refresh.md)
