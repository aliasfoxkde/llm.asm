# P2.13h — Current-source T5500 CPU and Volta baseline

## Result

Built the `planning/inkling-cpu-quant-hybrid-autotune` source at commit `698fb32` and ran its Qwen3-0.6B Q8_0 path on the T5500 X5675 CPU and physical GPU1 V100. The T5500 did not have NASM or a local `libcuda.so.1` in the WSL build environment, so NASM objects/PTX were assembled from this checkout and the Volta binary was linked on the T5500 against its installed driver. Both executable and model SHA-256 values are in the machine manifest.

The official Qwen3-0.6B checkpoint was exported using the repository's pinned fetch/export script. Its `.asmbin` SHA-256 matched the existing golden (`20b8484b...d1fd8`). Both backends consumed the same fixed 22-token prompt, context 256 and greedy output. CPU used the safe no-AVX build. GPU used the Volta build, one inference thread, the exact GPU1 UUID as the only CUDA-visible device, and the exclusive `/home/mkinney/LLM/.gpu.lock`.

| Backend | Threads | Repetitions | Prefill tok/s | Decode tok/s | Wall time | CPU utilization |
|---|---:|---:|---:|---:|---:|---:|
| X5675 SAFE_CPU | 1 | 1 | 1.03 | 0.76 | 30.62 s | 99% |
| X5675 SAFE_CPU | 6, pinned to CPUs 0–5 | 1 | 3.90 | 2.83 | 8.14 s | 457% |
| V100 GPU1 Volta | 1 host thread | 3 | median 557.54 (509.15–561.74) | median 483.73 (433.50–484.35) | 0.39–0.41 s | 86–89% |

All runs generated identical eight token IDs. Separate 151,936-element prefill logits from CPU (six threads) and GPU1 had cosine 1.0, maximum absolute difference `3.0040741e-05`, RMSE `6.0033512e-06`, KL(CPU‖GPU) `1.8569484e-12`, and matching top-1 token 70293. This confirms this Qwen3 CPU/Volta route's numerical agreement for the tested prompt.

At 100 ms sampling, GPU1 reached 1,099 MiB, 72% utilization, 71.54 W and 46°C; it returned to 0 MiB after each run. Its configured power limit remained 150 W. These values are short-run telemetry maxima and may miss briefer peaks.

## Host isolation and limits

The live check found GPU0 was not free: PID 1164 was serving the user's Qwen4 model with 14,889 MiB allocated. The benchmark exposed only GPU1 and did not stop, query through, or modify GPU0's service. During the three-run telemetry window GPU0 remained at 14,889 MiB and sampled 16–29%, 56.78–103.24 W and 71–72°C; a later snapshot showed it active at 99%, 87.08 W and 82°C. The live process is documented in the raw host observation.

The CPU and GPU capability preflights pass against a refreshed 19:26 UTC current-source T5500 fingerprint. An initial calibration preflight against the older 18:34 fingerprint was denied because it lacked the Qwen3 CPU backend record; no model probes started in that attempt. The refreshed environment fingerprint records the current CPU/Volta binaries and live inventory. P0.7 still has unresolved physical integration details and an earlier isolated over-limit sample. This bounded run does not clear sustained or dual-GPU operation. The T5500 GPU0 server must be stopped by its owner before a full-host/quiet-host run.

This is an `llm.asm` Qwen3 baseline. It is not Qwen4 or Inkling runtime support, and it does not complete the broader P2.13 regression matrix or P4.4 calibration UX.

## Evidence and validation

- Machine-readable [manifest and limitations](evidence/2026-12-08-p2-13h-t5500-current-source/manifest.json)
- Raw CPU/GPU logs, time data, logits, preflight output, live host observation and 100 ms GPU telemetry in [the evidence directory](evidence/2026-12-08-p2-13h-t5500-current-source/)
- `make inference-safe` and `python3 scripts/audit_isa.py --no-avx build/asm-llm-safe` — passed.
- `make gpu-volta` ran Volta extractor/module-builder tests (5 + 3 passed) and assembled every NASM object; the local target stopped at the expected WSL missing-driver-library check. Linking against the T5500 driver succeeded; its GPU1 runtime invocation passed.
- Qwen3 model-file SHA matched the pinned golden; CPU/GPU generated token IDs matched; CPU/GPU logit comparison passed with the metrics above.
