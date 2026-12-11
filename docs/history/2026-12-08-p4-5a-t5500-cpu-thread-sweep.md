# P4.5a — T5500 CPU thread and affinity sweep

## Scope and result

This bounded tuning task measured the current `llm.asm` Qwen3-0.6B Q8_0 SAFE_CPU path on the T5500. It completes the T5500 thread-count and process-affinity slice of P4.5. The parent P4.5 remains partial: Fedora CPU coverage, CPU ISA alternatives, P/E placement, and CPU expert workloads have not been measured.

The selected measured candidate is **5 inference threads pinned to CPUs 0–5**. Five finalist repetitions produced median prefill 4.07 tok/s (3.94–4.11), decode 3.10 tok/s (2.90–3.26), 444–457% process CPU, and 7.56–8.02 s wall time. The unpinned five-thread comparison produced 3.87 tok/s prefill (3.87–4.10), 2.96 tok/s decode (2.93–3.18), 450–466% CPU, and 7.58–8.10 s wall time. Using the calibrator's geometric mean of median prefill/decode, the pinned candidate scored 3.552 versus 3.385 unpinned (about 5.0% higher). This is a small workload-specific result, not a general CPU scheduling claim.

The initial three-repeat sweep covered 1–6 threads and tentatively ranked six threads highest because of a high sample. A five-repeat finalist comparison reversed that result: five threads were faster on both median prefill and decode and had lower run-to-run wall-time spread. All candidates in all three captures generated the same eight token IDs. The finalized CPU profile records five threads and affinity `0-5`; it is evidence only and is not automatically applied by the runtime.

## Workload and host

- Model: the pinned Qwen3-0.6B Q8_0 `.asmbin`, SHA-256 `20b8484b445c7632ae8f054131fa5e90bddd06700693aaed854c94f9910d1fd8`.
- Runtime: SAFE_CPU executable SHA-256 `6d4168cc057c3f2d9f7aa7182dbf856630c9254490fcad832b43d110f719dbee`, source commit `698fb32` plus the committed repeated-candidate calibration change `a1af15f`.
- Host: Dell T5500 / Xeon X5675, six physical cores and 12 logical CPUs, SSE4.2 reported; no AVX or AVX2 and no heterogeneous P/E cores. The CPU executable used the safe no-AVX build.
- Fixed request: 22-token prompt, context 256, greedy eight-token output. The 1–6 thread sweep used three repeats per candidate; five-vs-six and pinned-vs-unpinned comparisons used five repeats per candidate.
- GPU execution: none. `CUDA_VISIBLE_DEVICES` was empty for CPU benchmark processes. A passive GPU snapshot at 2026-12-08 20:06:11 UTC showed GPU0 (UUID `GPU-cdc2564a-ac60-dcd0-0664-580086167182`) at 14,889 MiB, 99%, 135.57 W / 150 W and 82°C; GPU1 (UUID `GPU-027a17b6-6c89-5218-6011-b90f4980362d`) was at 0 MiB, 0%, 24.96 W and 41°C. GPU0's hosted Qwen4 service remained active. Its concurrent host-side load may have influenced CPU timing; the benchmark did not control or interrupt that service.

## Thread sweep

| Threads | Prefill median (range), tok/s | Decode median (range), tok/s | Process CPU | Wall time range |
|---:|---:|---:|---:|---:|
| 1 | 1.02 (1.02–1.03) | 0.77 (0.77–0.78) | ~100% | 30.34–30.65 s |
| 2 | 1.96 (1.96–1.97) | 1.49 (1.48–1.49) | ~198% | 15.9 s |
| 3 | 2.73 (2.72–2.83) | 2.17 (2.16–2.19) | ~291% | 11.2 s |
| 4 | 3.63 (3.55–3.65) | 2.81 (2.79–2.82) | ~380% | 8.6 s |
| 5 | 4.13 (4.07–4.14) | 3.07 (3.02–3.26) | ~456% | 7.6 s |
| 6 | 3.99 (3.66–4.79) | 3.67 (3.05–3.69) | 457–526% | 6.53–7.94 s |

Thread 6's three-run sweep contains a 4.79 tok/s prefill observation; it was not treated as stable evidence. Five-repeat finalists measured five-thread medians 4.07/3.10 tok/s versus six-thread medians 3.72/2.88 tok/s (prefill/decode), with all token sequences identical. The finalist run ranges are preserved in the raw calibration JSON.

## Evidence and limitations

- [Three-repeat 1–6 thread sweep](evidence/2026-12-08-p4-5a-t5500-cpu/threads/), including per-run logs, calibration JSON, and measured profile.
- [Five-repeat 5-vs-6 finalist comparison](evidence/2026-12-08-p4-5a-t5500-cpu/finalists/), including raw logs, calibration JSON, and profile.
- [Five-repeat unpinned affinity comparison](evidence/2026-12-08-p4-5a-t5500-cpu/affinity/), including raw logs, calibration JSON, and profile.
- `make test-first-run-calibration` validates the repeated-candidate/profile behavior; see the AI work record for validation commands/results.
- CPU times are short-run measurements while the host also served the user's GPU0 Qwen4 process. There was no idle-host control sample, no exhaustive affinity mask search, and no confidence interval. Do not compare these figures directly with the GPU baseline or interpret them as Inkling/Qwen4 performance.
- Dense Qwen3 has no CPU expert-workload axis. No ISA kernel variants beyond SAFE_CPU were available for this X5675 target. P/E tuning is inapplicable to this homogeneous CPU.

## Next atomic work

Continue P4.5 with an independently captured CPU thread/affinity sweep on the Fedora target if its runtime and model fixture are available, then evaluate ISA variants where supported. Keep expert and P/E axes explicitly inapplicable or blocked until a matching model/hardware workload exists. Do not mark parent P4.5 complete from this T5500-only slice.
