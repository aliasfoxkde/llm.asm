# P1.60 Fedora CPU-only Qwen3 baseline refresh

- **Date/time:** 2026-12-04; Fedora target run 19:09:25–19:09:33 CDT for throughput sampling.
- **Status:** complete for a contended review baseline; no isolated performance claim.
- **Source:** clean archive of branch commit `6c5f289`, built on the target. GCC 16.2.1, NASM 3.02 and ld 2.46.1-1.fc44; static x86-64 executable SHA-256 `49558d3bedd3b2bdaf58c6f757b7f0a6c789ff16bf0d46d3d61eadb16f5e2867`.
- **Pinned inputs:** Qwen3-0.6B Q8_0 `.asmbin` SHA-256 `20b8484b445c7632ae8f054131fa5e90bddd06700693aaed854c94f9910d1fd8`; tokenizer SHA-256 `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4`.
- **CPU smoke:** raw prompt “The CPU computes”, greedy, 32 generated tokens, 2 threads pinned to CPUs 0–3, one warm-up and five measured repetitions, `nice -n 19`. Median prefill was 28.09 tok/s (22.48–30.97); median decode was 24.22 tok/s (22.64–28.44); maximum RSS 638,828 KiB. All six invocations exited 0 and had identical generated stdout hashes. Shared host load was 7.12–8.15 (1-minute); use these as contended review data only.
- **Validation:** build, math/SIMD, CPU feature tests (9 mocked cases plus live inventory), and startup gate tests (9 mocked cases plus reject/help checks) passed. Four preserved Qwen3 prompt goldens matched; seven architecture variants passed the NumPy reference; 27/27 KV snapshot checks passed. A one-chunk WikiText check scored 255 of 298,938 loaded tokens and reported PPL `12.2721 ± 2.6910` in 73 seconds; this is a preliminary regression check, not the P1.13 multi-chunk quality screen.
- **Hardware safety:** Fedora RTX 5060 Ti was occupied at 99–100% with 15,015/16,311 MiB allocated. It was not used. P0.10 remains closed; T5500 V100 physical integration remains blocked by P0.7. No GPU task was started.
- **Artifact recovery note:** the first read-only inventory looked only in the target’s conventional model location and did not find matching assets. A follow-up search found the exact pinned model and tokenizer in ignored source build artifacts; a clean archive of commit `6c5f289` and these inputs were staged in task scratch and hashes verified. The prior golden fixture was recovered from Fedora scratch with its recorded SHA-256; it was not regenerated.

## Evidence

See the [machine-readable manifest](evidence/2026-12-04-p1-60-fedora-qwen3-baseline-manifest.json), [raw benchmark runs](evidence/2026-12-04-p1-60-fedora-qwen3-cpu-benchmark.txt), [build and test output](evidence/2026-12-04-p1-60-fedora-build-validation.txt), [artifact hashes](evidence/2026-12-04-p1-60-fedora-build-artifacts.txt), [model regressions](evidence/2026-12-04-p1-60-fedora-qwen3-regression.txt), [architecture/snapshot result](evidence/2026-12-04-p1-60-fedora-architecture-regression-summary.txt), [WikiText PPL output](evidence/2026-12-04-p1-60-fedora-wikitext-ppl.txt), [initial live gate capture](evidence/2026-12-04-p1-60-fedora-live-gate.txt), and [initial availability record with resolution](evidence/2026-12-04-p1-60-fedora-baseline-gate.json).

## Next atomic task

P1.61: attempt a current-branch CPU-only SAFE_CPU baseline on the X5675 over the configured T5500 connection. Recheck connectivity and current target state before staging/running. Do not run GPU work: P0.7 physical integration and P0.10 occupancy/safety gates remain closed.
