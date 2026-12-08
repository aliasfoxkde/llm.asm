# AI work record — Inkling GPU1 smoke

- **Date/time:** 2026-12-08 18:46–18:49 UTC
- **Task:** P0.19f.3
- **Repository/branch:** aliasfoxkde/llm.asm, planning/inkling-cpu-quant-hybrid-autotune
- **Starting commit:** abec3af
- **Agent/runtime:** Codex; exact runtime version unavailable
- **Skills:** task-execution, hardware-inventory, benchmarking, docs-maintenance repository skills had been read/applied during this work sequence
- **Tools:** SSH/SCP to numeric host 192.168.0.203, flock, llama-server, curl, nvidia-smi, sha256sum, Git, Python 3
- **Artifact validation:** local T5500 IQ3_S file was 11,425,259,648 bytes and matched official hash 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb.
- **Execution:** upstream llama.cpp 72a780e6a6b5e64aee96379f67765760003d7948; all model layers; only GPU1 UUID visible; one thread/slot; context 512; batch 128; microbatch 64; F16 KV; exclusive /home/mkinney/LLM/.gpu.lock.
- **Result:** 28 prompt / 48 completion tokens; normal stop; answer 2; 46.667 prompt tok/s; 50.009 decode tok/s; 1.540 s request time. One-second sampling: GPU1 10,541 MiB, 77%, 50 C, 139.74 W peak; configured power limit 150 W; returned to 0 MiB.
- **GPU0 isolation and anomaly:** the existing hosted llama-server PID 1164 remained allocated at 14,889 MiB and was not visible to or changed by the test process. In the same passive telemetry, GPU0 ranged 71–99%, reached 81 C and had one 178.88 W reading against a configured 150 W limit. This was observed on the already-running user service and is not attributed to our GPU1 workload.
- **Failed attempts:** the first server load succeeded but a malformed JSON request was rejected before inference; the server shut down and GPU1 returned to 0 MiB. A following orchestration attempt stopped before starting the server because its work-directory variable was not exported. Neither attempt changed GPU0 or the repository artifacts. The final retry succeeded.
- **Validation:** raw response reports the expected answer and finish_reason=stop; telemetry confirms GPU1 cleanup; final snapshot at 18:49:20 UTC showed GPU1 at 0 MiB and GPU0 still allocated to PID 1164. Local evidence JSON parsing and git diff --check passed. Documentation validation still reports nine pre-existing broken historical/build links, being handled separately.
- **Limitations/blockers:** one smoke only; GPU0 was active, so measurements are not isolated. This is upstream llama.cpp, not llm.asm inference. An above-limit GPU0 sample was recorded, and P0.7 physical/power qualification remains unresolved; defer further GPU work pending reconciliation of the sample with the configured cap and a fresh gate review.
- **Result:** P0.19f.3 smoke evidence is complete; P0.7 remains open.
