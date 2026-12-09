# Current project state

Updated 2026-12-09 after the repeated Inkling CPU/GPU1 references and P3.6b.1 quiet-host mapped-read benchmark. This is a compact handoff, not a second task tracker. The [phase checklists](../tasks/README.md) own status; reports and evidence own detailed results; the [chronology archive](../history/2026-12-08-memory-chronology-archive.md) preserves prior memory entries.

## Repository

- Repository: `aliasfoxkde/llm.asm`; active branch: `planning/inkling-cpu-quant-hybrid-autotune`.
- Latest pushed commit: `4974506` — quiet-host synthetic T5500 mapped-read repeats and current task evidence.
- P5.3d one-command Automatic Qwen3 workflow completed end to end on T5500 GPU1. Details and limits are in the [report and evidence](../history/2026-12-08-p5-3d-automatic-runtime.md).
- Python is used for orchestration, validation and benchmark tooling. Production inference paths remain native C, assembly and PTX.

## Active priorities and gates

- P0 remains accepted with explicit blockers. The active atomic item is **P0.7**, T5500 V100 platform and power qualification. The exact carrier, PSU, cabling and auxiliary-power routing remain unknown, and the historical 188 W `dmon` sample versus the configured 150 W limit is unreconciled. Bounded single-GPU1 tests are user-authorized; sustained stress and dual-GPU tests remain gated. Do not change the cap or touch GPU0.
- P0.10 RTX runtime remains blocked by the retained allocation on the Fedora RTX 5060 Ti.
- `llm.asm` still has no complete Inkling or Qwen4 inference runtime. P1 contains many validated CPU graph/operator slices, not full-model generation.
- P3 model/runtime scheduling, exhaustive P4 tuning and most P5 UX remain open. P5.3 is now complete for the validated Qwen3 Automatic workflow; P5.4 adds an offline constrained profile selector; P5.5 captures Custom weights while declining to score unsupported dimensions; P5.6 exposes reversible allowlisted Expert edits; P5.10 documents these controls. None implies Inkling/Qwen4 runtime support or changes physical GPU gates.

## Verified model and GPU facts

- The requested ISTA-DASLab Qwen4-35B-A3B GSQ-RCO IQ3_XXS model, BF16 n-gram shard and Pi-Agent v2 adapter are present at `/data/models/qwen4-test/ISTA-GSQ-RCO-IQ3_XXS/` on T5500. Their hashes and immutable revisions are recorded in [P0.19f artifact evidence](../history/evidence/2026-12-07-qwen4-ista-pi-artifact-validation.txt).
- That exact model completed a full-offload upstream `llama.cpp` smoke on physical GPU1 at context 512: answer `42`, 51.40 prompt and 33.51 decode tok/s, peak 13,941 MiB, 80%, 54°C and 96.58 W. These are one-request smoke timings collected during CPU-pilot contention, not an isolated baseline. See [report](../history/2026-12-08-qwen4-ista-gpu1-full-offload.md).
- Inkling IQ3_S has now been measured in upstream `llama.cpp` on T5500 CPU and GPU1. Three CPU-only requests on six threads measured median 1.326/1.148 tok/s prefill/decode with 587% median process CPU utilization and 11.35 GiB peak RSS. Three GPU1 requests measured median decode 56.20 tok/s; GPU prefill has one uncached sample only. GPU1 sampled 149.98 W / 53°C / 10,529 MiB, then returned to 0 MiB after cooldown. **Inkling has not been run on GPU0**, and no GPU0 Inkling benchmark stats exist. See [CPU report](../history/2026-12-09-inkling-cpu-repeat.md) and [GPU1 report](../history/2026-12-09-inkling-gpu1-repeat.md).
- **P3.6b.1:** three quiet-host synthetic T5500 GPU1 repeats passed exact checksum parity. Direct mapped-read medians for hot/sequential/random patterns were 299.867/351.811/351.209 µs versus staged gather+H2D at 660.741/680.747/775.920 µs. This is not model-derived and does not select a production policy. See [report and evidence](../history/2026-12-09-p3-6b-t5500-quiet-repeat.md).
- Fresh live T5500 sample at 2026-12-09 00:14 UTC: GPU0 server PID 1164 remained allocated at 14,889 MiB and 0%; GPU1 was idle at 0 MiB / 0% / 25.94 W / 41°C; the shared GPU lock was free. The GPU0 process was not stopped or changed.
- T5500 is reached by numeric IP `192.168.0.203`. GPU1 is V100-SXM2 16 GiB, UUID `GPU-027a17b6-6c89-5218-6011-b90f4980362d`, PCI `0000:04:00.0`, CC7.0. At the latest passive sample it was idle: 0 MiB, 0%, 24.96 W, 41°C.
- At 20:50:59 UTC on 2026-12-08 GPU0 showed 14,889 MiB, 38%, 135.95 W and 79°C; the long-running process is user-hosted. Utilization and power vary across passive samples. Do not stop, query through, or reconfigure that service. Every project GPU1 workload must hide GPU0 and hold the T5500 GPU lock. See [passive snapshot](../history/evidence/2026-12-08-p0-7-gpu-refresh/passive-gpu-snapshot.txt).
- The pinned CPU-only Qwen4/Inkling constrained-choice pilot finished: Qwen4 base 49/100, Pi-Agent 49/100, Inkling 14/100. This 100-item multiple-choice pilot does not establish broad capability superiority. See [final report](../history/2026-12-08-p0-19b-cpu-pilot-v7-final.md).

## Recent validated work

- **P5.7b.1–.5:** Qwen3 CPU/GPU1 profiles cover repeated general-chat, simple coding and arithmetic prompts; CPU/GPU outputs match, and a 128-token reasoning probe returned the correct answer. A 1,024-token synthetic prefill at context 2,048 measured 516.85 tok/s on GPU1 (147 W/54 C sampled, then 0 MiB). A CPU-only two-request probe measured 1.99× aggregate throughput vs serial on separate physical cores. P5.7b.4 measured three serial/concurrent GPU1 pairs: 0.859 s vs 0.714 s median pair time, 1.204× aggregate throughput, with per-request median rising from 0.420 s to 0.690 s. P5.7b.5 compared a 567-token natural-text retrieval task: CPU five-thread medians 4.63/2.91 prefill/decode tok/s and GPU1 525.57/370.67; all six runs returned the expected label. GPU1 sampled 138 W/49 C and returned to 0 MiB; GPU0 PID 1164 remained at 14,889 MiB. Fixed 32-token reasoning output was incomplete; broader quality and server batching/scheduling remain open. GPU0 was untouched. See [report](../history/2026-12-08-p5-7b-qwen3-workload-microprofiles.md).
- **P5.8/P5.10:** provenance-bound profile bundles revalidate evidence without applying settings; the new [runtime configuration guide](../user-guides/runtime-configuration.md) documents supported workflows and limits. `make docs-check` and its six tests pass. Inkling has not run on GPU0. A fresh passive query found GPU0 occupied by user-hosted llama-server PID 1164 (14,889 MiB, 0% utilization). GPU1 idle at that instant. Passive DMI has no Type 39 PSU record; GPU1 PCIe advertises a 225 W slot-power capability while NVIDIA reports current/requested 150 W and default/max 300 W. This does not identify/qualify the physical PSU, carrier or wiring and does not resolve P0.7. No process was stopped and no Inkling GPU0 workload was started.

- **P5.3a, commit `57df4ff`:** deterministic offline profile recommendation. GPU-visible input selected Volta GPU1; GPU-hidden input selected unpinned CPU with five threads. The replay hashes existing calibration artifacts and does not run inference. `make test-runtime-config`, `make docs-check`, bytecode compilation and `git diff --check` passed. Evidence: [report](../history/2026-12-08-p5-3a-automatic-profile-recommendation.md).
- **P1.439:** project-owned SSSE3 IQ4_NL×Q8_0 expert down-projection validated and enabled on T5500 for the fixed layer-4 CPU slice. It does not establish full Inkling inference. See [T5500 report](../history/2026-12-08-p1-439-t5500-validation.md).
- **P4.5a / P4.6a:** bounded T5500 CPU thread/affinity sweep and Qwen3 GPU prefill route source audit are recorded in the [history index](../history/README.md).

For authoritative priorities and support claims use [tasks](../TASKS.md), [features](../FEATURES.md), [roadmap](../ROADMAP.md) and the [benchmark protocol](../benchmarks/README.md).

- **P5.3b/c, commit `b7737f8`:** provenance-checked runner applied a Qwen3 recommendation once on SAFE_CPU and once on UUID-pinned GPU1; short smoke only, GPU0 unchanged. See [report](../history/2026-12-08-p5-3b-runtime-application.md).
- **P5.3d, commits `0533996`, `7f8dfc9`, `8f3e59d`:** one-command calibration/recommend/apply completed a T5500 GPU1 run with token parity and unchanged GPU0; exact results and source-binary limits are in the [P5.3d report](../history/2026-12-08-p5-3d-automatic-runtime.md).
- **P4.4a, commit `76c9ad8`:** calibration records live selected-GPU identity/idle checks before startup and before each GPU probe; runtime profile application shares the same check. Mocked regression and docs tests pass. See [report](../history/2026-12-08-p4-4a-live-gpu-preflight.md).
- **P5.3d complete for Qwen3:** `scripts/automatic_runtime.py` composes calibration, recommendation and runner execution, preserves stage results, supports plan-only mode, and binds config path/hash/workload to the exact model. See the [target run report](../history/2026-12-08-p5-3d-automatic-runtime.md).
- **P5.4:** deterministic Pareto selector replays the archived T5500 calibration with GPU1-selected and CPU-only constrained results; offline only. Committed with the P5.4 report/evidence. See [report](../history/2026-12-08-p5-4-optimal-profile.md).

- **P5.5:** Custom objective-weight CLI accepts the four requested dimensions. The speed-only T5500 replay selected the recorded GPU1 profile; mixed weights returned `needs_measurements` for intelligence/quality, concurrency and latency. No inference ran. See [report](../history/2026-12-08-p5-5-custom-preferences.md).

- **P5.6:** T5500 validated the reversible Expert path (5 threads, context reset to 256) and safely rejected `runtime.cpu_isa`; no inference was launched. See [report](../history/2026-12-08-p5-6-expert-mode.md).

- **P5.7a:** the initial profile audit found no class-matched batch/concurrency or long-context data and no supported-runtime coding/reasoning profile evidence. P5.7b later added bounded Qwen3 profiles; broader workload coverage remains open. See the [audit](../history/2026-12-08-p5-7a-workload-evidence-audit.md) and [profile report](../history/2026-12-08-p5-7b-qwen3-workload-microprofiles.md).
