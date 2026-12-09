# P2.13i — Current-branch T5500 SAFE_CPU and Volta refresh

**Measured:** 2026-12-09 06:16–06:19 UTC on T5500 (`192.168.0.203`) from branch commit `2c770ee`. The pinned Qwen3-0.6B Q8_0 workload completed on six-thread SAFE_CPU and UUID-routed V100 GPU1. CPU and GPU generated identical tokens and matched all 151,936 prefill logits within the prior tolerance.

## Baseline

A fixed 22-token prompt was evaluated at context 256 with greedy generation of eight tokens. CPU used the safe scalar Q8 build with six threads pinned to CPUs 0–5. One CPU run measured 5.15 prompt and 4.07 decode tok/s, 563% process CPU, 6.01 seconds wall time, and 636,544 KiB peak RSS.

The separate Volta build used one host thread and exposed only GPU1 UUID `GPU-027a17b6-6c89-5218-6011-b90f4980362d` (PCI `0000:04:00.0`). Three runs each took 0.41 seconds. Prefill was 539.06 / 558.09 / 555.91 tok/s (median **555.91**); decode was 466.13 / 484.95 / 485.09 tok/s (median **484.95**). The process used 88–89% of one CPU core. At 100 ms telemetry sampling, GPU1 reached 983 MiB, 70% utilization, 64.44 W and 45°C. The configured 150 W cap was unchanged. After cooldown GPU1 returned to 0 MiB / 0% / 25.46 W / 41°C, and the shared lock was free.

All three GPU runs generated the same eight tokens as SAFE_CPU: `70293,14324,7269,6172,65192,44378,553,3070`. Each compared 151,936 logits with cosine `0.9999999999995`, maximum absolute difference `3.0040741e-05`, RMSE `6.0033513e-06`, and KL(CPU‖GPU) `1.85743e-12`. The source/build artifact archive comes from this branch; the CPU and Volta executable hashes match the binaries recorded in P2.13h.

## Isolation and limits

The project process exposed only GPU1 under the exclusive `/home/mkinney/LLM/.gpu.lock`. GPU0's existing hosted Qwen4 service was not exposed to or changed by the test; its post-run allocation remained 14,889 MiB at 0% sampled utilization. No sustained, dual-GPU or GPU0 workload ran.

This validates a bounded **Qwen3** path in `llm.asm`. It does not establish the requested ISTA Qwen4 model in `llm.asm`; that model's GPU1 evidence is through upstream llama.cpp in the P0.19f.7/.8 reports. It also does not close P0.7: the physical PSU/carrier/wiring identity and historical above-limit telemetry remain unresolved. Short 100 ms telemetry can miss transients.

## Evidence

- [Machine-readable manifest, raw logs, logits, telemetry and exact binaries](evidence/2026-12-09-p2-13i-t5500-current-source-refresh/)
- [Evidence verifier](../../scripts/verify_p2_13i_t5500_refresh.py)
- [P0.19f.8 ISTA Qwen4 GPU1 smoke](2026-12-09-qwen4-ista-gpu1-current-refresh.md)
