# AI-assisted work record — GPU route audit follow-up

- **Date:** 2026-12-08.
- **Task IDs:** P2.8/P2.9 evidence closeout; P2.13 preparation; P0.19b pilot monitored without intervention.
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`.
- **Commits pushed during this continuation:** `2759723` (Volta route), `dc277b4` (raw evidence), `ba4a91d` (audit/task handoff refresh).
- **Agent/runtime:** Codex API session; exact model version unavailable.
- **Skills:** repository `benchmarking`, `hardware-inventory`, `docs-maintenance`, and `task-execution`; the four applicable skill files were read earlier in this resumed work.
- **Tools:** `rg`, `sed`, `git`, `make`, Python, SHA-256, `ssh`/`scp` to T5500 numeric IP `192.168.0.203`, and `nvidia-smi`, `ps`, and `ldconfig` checks. The follow-up JIT-loaded the Volta module on GPU1; no model workload or sustained test was run. No external network research was needed; prior primary-source audit is linked in the P2.8/P2.9 records.
- **Audit findings:** globally ignored `*.log` and `*.bin` patterns had excluded the raw GPU logs and logits from the first milestone commit. The evidence follow-up force-added all run logs and three logits arrays, corrected the manifest list, and refreshed the historical design audit. The locally regenerated PTX module hash exactly matches the T5500 module hash (`093cf5ba5f83e66fd26489fef214f034679ff4be17d308eae2d53fab121a6397`); remote binary and Qwen3 model hashes match the manifest (`1261e52a37a4dbfcaf298877619dc204022dfc7d480de64e24e93743e94f2b46`, `20b8484b445c7632ae8f054131fa5e90bddd06700693aaed854c94f9910d1fd8`).
- **Validation:** `make docs-check`; `make test-inference-safe test-volta-ptx-extraction`; `make test-safe-math test-safe-q8 test-safe-tp-q8 test-safe-dispatch test-q4-kernel test-q4-k-q8-k test-q5-kernel test-q6-kernel test-tensor-metadata`; `git diff --check`; JSON manifest parse. All passed. The SAFE_CPU audit found no VEX/AVX instructions. Results include SAFE_CPU synthetic Qwen3 cosine 1.0 / max error `7.63e-06`, scalar/threadpool Q8 and quantized row oracles passing.
- **T5500 state at last check:** P0.19b v7 remains active (PID 442520), first Qwen4+Pi-Agent v2 arm at 45/100 responses. GPU1 (`0000:04:00.0`) was idle at 0 MiB/0%; GPU0 remained allocated to the user service (14,855 MiB, 0%). No pilot processes or services were stopped or changed.
- **Limitations / next gate:** P2.9 throughput is still provisional due to SMT contention with the pilot; repeat after the pilot releases CPUs 0–5. P2.13 long-context/KV/ternary/reliability matrix remains incomplete, with sustained stress and dual-GPU checks gated by P0.7 and RTX work by P0.10. The current `llm.asm` runtime still does not support Qwen4 or Inkling.

## GPU route build audit

The GPU route review found that `CUDA_LIBDIR` defaulted to `/usr/lib/wsl/lib`, which prevented an unconfigured Linux T5500 build from linking even though its driver library is visible through `/lib/x86_64-linux-gnu`. The Makefile now detects the linker-visible `libcuda.so.1` directory through `ldconfig`, retains the WSL path as a fallback, and reports an actionable error when the library is unavailable. GPU build and test targets share the check. GPU documentation now describes the detection and override behavior.

Validation: local `make gpu-volta` assembled the SAFE_CPU host and generated PTX, then stopped at the new explicit diagnostic because this Debian worker container has no `libcuda.so.1`. Running the Makefile's exact `CUDA_LIBDIR` expression on T5500 resolved `/lib/x86_64-linux-gnu`. I staged the locally assembled host objects and PTX on T5500, linked with its driver library, JIT-loaded the module on `CUDA_VISIBLE_DEVICES=1`, and resolved all 23 exports. GPU1 returned to 0 MiB / 0% utilization; GPU0 remained at 14,855 MiB / 0%. Local `make p1-439-bench-runner`, `make docs-check`, `git diff --check`, and the Volta PTX extraction/module-builder tests passed. This verifies build portability and module loading, not a fresh model benchmark; Qwen3 GPU inference remains the previously documented provisional baseline while P0.19b occupies SMT sibling cores.

A bounded operator recheck under the shared GPU lock then passed the canonical Q8_0 matvec, ternary DP4A matvec and three-token ternary batched matmul on GPU1. Maximum absolute errors were `1.1097636e-06` against the independent FP64 Q8 oracle and `0.00012207031` for both ternary paths. GPU0 stayed at 14,855 MiB / 0%; GPU1 returned to 0 MiB / 0% at 44°C. Raw logs, before/after telemetry, PTX hashes and limits are recorded in the [P2.13 regression report](2026-12-08-p2-13-volta-operator-recheck.md) and [evidence](evidence/2026-12-08-gpu-volta-operator-recheck/). No timing or full-model ternary claim was made.

For P1.439, the T5500 runner, runtime libraries, fixed benchmark bundle and harness were staged under `/tmp/p1-439-t5500`; hashes, `ldd`, and CLI preflight passed. The benchmark was not run because the P0.19b pilot still occupies CPUs 0–5, whose SMT siblings are CPUs 6–11. The first arm was at 75/100 at 09:28 UTC. See the [preflight report](2026-12-08-p1-439-t5500-preflight.md) and [manifest](evidence/2026-12-08-p1-439-t5500-preflight.json).

An ELF dependency audit then found the first staged P1.439 runner was an older manually compiled artifact with no `NEEDED` entries for the dispatch libraries; it had not been run with benchmark inputs. I forced `make -B p1-439-bench-runner`, verified all four project shared libraries in `readelf`/`ldd`, restaged the corrected binary, and validated its hash and usage path. A one-iteration local correctness smoke passed for both IQ4 scalar and SSSE3 modes, with max parity error `2.86102295e-06` (SiTU) and zero for other outputs; this is not a performance result. The pinned pilot runner also passed integrity checks for 77/77 rows at 09:32:53 UTC. No T5500 CPU benchmark was started.

At 09:37:56 UTC, the pinned pilot runner passed integrity validation for 79/79 rows (unique IDs, valid available choices, normal stops, zero request errors, exact runner hash). The six-thread server remained pinned to CPUs 0–5; sampled temperatures were 66–73°C. GPU1 remained idle and GPU0 stayed at 14,855 MiB / 0%. No score or aggregate was calculated. See [live audit](evidence/2026-12-08-p0-19b-live-audit-093756Z.json).

The current Inkling quant coverage audit found a stale `docs/TASKS.md` statement claiming 30 tensors lacked decoders, although P1.90/P1.119–P1.121 and the deterministic coverage audit show all 15 type decoders/readers and complete reader/actual-parity evidence for all 704 tensors in both pinned variants. I corrected the summary, removed the resolved P1.61 network blocker from the current audit output (`542cef0`), and saved a current source-pinned audit report. The Qwen3-only converter and absent Inkling runtime remain the architecture blockers.

## Continued validation

After the initial audit commit, documentation handoff commits `e0f7bfb`, `24d5294`, and `b389bf8` clarified the normal-vs-Volta boundary and logged live pilot progress. Additional local checks passed: forced `make -B check-all` rebuilt the static x86-64 inference executable, 32-bit OS image, and training executable; `make test-math test-cpu-features test-cpu-gate` passed the pure-assembly math/Q8 tests, nine mocked CPU-feature cases, live CPU inventory, nine mocked startup-gate cases, and unsupported-CPU failure checks. The SAFE_CPU, Q8/Q4_K/Q5_K/Q6_K, tensor metadata, docs, and Volta PTX checks listed above also passed. At the latest passive T5500 check, the first pilot arm had 49/100 rows and GPU1 remained idle; no remote workload was started.


A read-only P0.19b audit at 2026-12-08 08:46:11 UTC validated 50/50 saved rows in the current first arm against the pinned dataset and runner; all 50 were valid available choices with `finish_reason=stop`, zero request errors, and no score/aggregate computed. The runner hash matched its manifest. GPU1 was idle at 0 MiB while GPU0 remained user-owned. The exact snapshot is [here](evidence/2026-12-08-p0-19b-live-audit-084611Z.json).


The local execution client was separately inventoried as Debian 13.7 on an AMD Ryzen 7 5700U (8 cores / 16 threads, AVX2), with NASM 2.16.03, GCC 14.2.0, make 4.4.1, Python 3.13.5, and Git 2.47.3; `nvidia-smi` and `libcuda.so.1` are absent. This is a Codex worker container, not the Fedora or T5500 target. A remote `rg` invocation confirmed ripgrep is absent on T5500; subsequent searches use standard utilities. The P1.439 local `make test-iq4-nl-runtime` check also passed scalar/SSSE3/automatic bitwise parity, the `-128` fallback and the independent oracle (1/36/288 blocks).


At 2026-12-08 08:50:08 UTC, a passive check found 52/100 response rows in the first arm, the runner and llama-server still active with server affinity 0–5, GPU1 idle at 0 MiB, and GPU0 unchanged. The new scan also confirmed T5500 does not have `rg`, while the Codex worker container is Debian 13.7 on a Ryzen 7 5700U and lacks `nvidia-smi`/`libcuda.so.1`; see the refreshed [tool inventory](../tools/inventory.md).


A passive check at 2026-12-08 08:52:59 UTC found the v7 first arm at 54/100 rows with the pilot and server still active. GPU1 remained idle at 0 MiB and GPU0 remained at 14,855 MiB / 0% utilization. No score was calculated.


The P2.9 manifest now pins its tested binary/PTX provenance to implementation commit `2759723`, the corresponding Git tree OID, and the commit-patch SHA-256. This closes the source-lineage ambiguity created by the original build being performed from a dirty tree.


At 2026-12-08 08:55:29 UTC, read-only validation covered 56/56 saved responses: unique IDs, valid available letters, normal stops and no request errors; the runner hash matched its manifest. The Qwen4 server used six threads pinned to CPUs 0–5 and `ps` reported 593% accumulated process CPU (about 98.8% of those six cores; not a per-core measurement). GPU1 remained idle and GPU0 unchanged. No partial score was calculated. See the [snapshot](evidence/2026-12-08-p0-19b-live-audit-085529Z.json).


At 2026-12-08 08:57:54 UTC, the first v7 pilot arm was still running and had 58/100 response rows. GPU1 remained idle at 0 MiB; GPU0 remained unchanged.


At 2026-12-08 09:01:01 UTC, the first v7 arm had 61/100 rows; pinned-runner integrity validation passed for all 61 (unique IDs, available answers, normal stops, zero request errors, exact runner hash). No score was calculated. The server remained active on CPUs 0–5 at six threads, reporting 593% accumulated process CPU. GPU1 was idle at 0 MiB and GPU0 unchanged. Snapshot: [live audit](evidence/2026-12-08-p0-19b-live-audit-090101Z.json).


For P0.7, I checked NVIDIA’s official legacy GPU device list after the passive PCI refresh; it maps PCI device `10DE:1DB1` to Tesla V100-SXM2-16GB. It provides no carrier/baseboard identification, so physical carrier and power-path qualification remains unresolved. No third-party PCI database claim was used to identify the carrier.


At 2026-12-08 09:05:26 UTC, pinned-runner integrity validation passed for 63/63 rows in the first v7 arm (unique IDs, valid available answers, normal stops, zero request errors; no score). The six-thread server remained pinned to CPUs 0–5. Sampled CPU core temperatures were 66–75°C with the sensor high threshold at 80°C. GPU1 was idle at 0 MiB; GPU0 remained at 14,855 MiB / 0%. See the [snapshot](evidence/2026-12-08-p0-19b-live-audit-090526Z.json).


At 2026-12-08 09:09:37 UTC, pinned-runner validation passed for 64/64 first-arm rows (unique IDs, valid available answers, normal stops, zero request errors, exact runner hash). Six threads remained pinned to CPUs 0–5; sampled cores were 68–76°C against an 80°C sensor high. GPU1 was idle and GPU0 remained user-owned. No partial score was calculated. Snapshot: [live audit](evidence/2026-12-08-p0-19b-live-audit-090937Z.json).


At 2026-12-08 09:20:06 UTC, read-only validation passed for 70/70 rows in the first v7 arm: unique IDs, valid available letters, `finish_reason=stop`, zero request errors, and exact runner hash. The six-thread T5500 server remained pinned to CPUs 0–5; sampled cores were 66–75°C against the 80°C sensor high. GPU1 remained idle and GPU0 stayed at 14,855 MiB / 0%. No score or aggregate was calculated. Snapshot: [live audit](evidence/2026-12-08-p0-19b-live-audit-092006Z.json).
