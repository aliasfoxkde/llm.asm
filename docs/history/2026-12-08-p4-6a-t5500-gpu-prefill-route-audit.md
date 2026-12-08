# P4.6a — T5500 GPU prefill route audit

## Result

Ran five repeated A/B pairs on the T5500 V100 GPU1 using the current-source Qwen3-0.6B Q8_0 executable, a fixed 22-token prompt, context 256, one inference thread and eight greedy output tokens. The normal mode measured median prefill 563.76 tok/s (545.44–566.66) and decode 483.11 tok/s (465.64–484.38). `--seq-prefill` measured 566.90 tok/s (559.86–567.21) and 483.38 tok/s (482.00–483.94). All ten outputs were the same token sequence, and each run used 86–89% of one host CPU core, about 733.5 MiB RSS, and 0.38–0.40 s wall time.

**These numbers are not a batched-versus-sequential GPU prefill performance comparison.** Source inspection explains why: `gpu_prefill` immediately returns 0 when `g_t2 == 0`; `main.asm` then falls back to per-token prefill. The function's source comment states that the batched path is ternary-only. The Qwen3 Q8_0 model is not ternary, so both A/B arms execute the same GPU prefill route. The small timing difference is normal run variation and must not be attributed to a kernel optimization. This audit closes only the question of whether this Qwen3 workload reaches the existing batched GPU prefill path.

## Hardware and isolation

- T5500 GPU1: Tesla V100-SXM2-16GB, CC 7.0, UUID `GPU-027a17b6-6c89-5218-6011-b90f4980362d`, PCI `0000:04:00.0`.
- The binary saw only this GPU UUID via `CUDA_VISIBLE_DEVICES`; the run held `/home/mkinney/LLM/.gpu.lock` and verified GPU1 had 0 MiB allocated before launch.
- At 100 ms sampling, GPU1 peaked at 983 MiB, 73% utilization, 130.45 W and 47°C; the configured limit remained 150 W. It returned to 0 MiB after the run. GPU0's hosted Qwen4 service remained isolated and untouched; it held 14,889 MiB before and after. The short run did not exercise sustained or dual-GPU behavior.
- Model SHA-256: `20b8484b445c7632ae8f054131fa5e90bddd06700693aaed854c94f9910d1fd8`. GPU binary SHA-256: `748d423165cc7b8deee438f8da2c61dbe718255e0960e1f6bed5e41ea8d7e92b`. Runtime source represented by binary: `698fb32`; no changes to the inference or GPU assembly sources exist through documentation/evidence commit `cf67054`.

## Evidence and next gate

- [Five-repeat A/B logs, timings, and 100 ms GPU telemetry](evidence/2026-12-08-p4-6a-t5500-gpu-prefill/final/).
- [Partial setup attempt](evidence/2026-12-08-p4-6a-t5500-gpu-prefill/attempt-1/) is retained and explicitly excluded: one valid run completed before a token-printing assertion stopped the script; its telemetry sampler was cleaned up. An earlier CSV parsing preflight failure launched no workload.
- Source gate: [`gpu_prefill` ternary-only guard](../../01-qwen3-inference/main.asm#L816) and [`gpu_prefill` early return for non-ternary models](../../shared/gpu.asm#L966).
- Validation: all five runs per arm exited 0; each emitted the expected eight token IDs; checksums and raw logs are retained. The A/B does not provide a GPU tuning result.

P4.6 remains open. A meaningful full-model batch/concurrency comparison requires a model/runtime candidate that actually enables `g_t2`, plus a configurable batch or other independent GPU candidate axis. Inkling is still not an `llm.asm` inference route, so no Inkling GPU0 or GPU1 performance claim follows from this test. Further GPU work must remain within P0.7's bounded-use gate.
