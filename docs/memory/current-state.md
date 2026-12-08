# Current project state

Updated 2026-12-08 11:10 UTC. This page is a compact handoff; phase checklists own task status, reports own results, and the [archived chronology](../history/2026-12-08-memory-chronology-archive.md) preserves prior memory entries.

## Branch and recent work

- Repository: `aliasfoxkde/llm.asm`; active branch: `planning/inkling-cpu-quant-hybrid-autotune`.
- Recent milestones: P3.1 defines the non-owning memory-region lifecycle; P3.2 provides a tested read-only whole-file mapping; P3.3 adds a Qwen4 PLE CPU lookup prototype using pinned upstream formula and caller-supplied metadata. A bounded read of one real 256-byte row matched `gguf-py`; this is not a parser, model integration or benchmark. P3.4 adds a bounded staging pool and a test-only CUDA backend; one 4 KiB registration plus 512-byte copy parity passed on UUID-pinned T5500 GPU1, with clean unregister and no kernel launch. P3.5a proves a device kernel can read a 4 KiB read-only host-file mapping on V100 with exact CPU/GPU parity; RTX parity is still gated by P0.10. Neither feature is integrated with model inference; P0.7 still gates sustained/dual-GPU work. `78a0c33` fixed the remaining numeric `GPU_VOLTA_DEVICE=1` Makefile default and passed a locked UUID-selected module JIT check; all Volta Make test targets now default to exact GPU1 UUID. `d1b0028` fixed the generic `gpu-test` target's missing device filter; it now defaults to GPU1 UUID so GPU0 stays hidden, though its sm_80 PTX cannot run on V100. `c7c300e` refreshed P0.19b integrity at 42/100. `88178f2` refreshed P0.19b integrity at 35/100; `6db12de` refreshed the roadmap/task index GPU state; `08b6aa2` recorded a UUID-pinned 1,024-token prefill smoke; `d65af53` refreshed per-device GPU support claims; `3546739` recorded five UUID-pinned Volta Qwen3 repeats with identical tokens; `d56c47f` switched T5500 GPU1 instructions to exact UUID selection and validated module/operator/model routes. The experimental route remains bounded Qwen3-only; measured timing is not a quiet-host baseline. `47f43f6` captures P1.439 runner provenance and clean rebuild evidence; its T5500 performance gate remains deferred until P0.19b releases the physical cores. Earlier GPU milestones include `63c0f5c` (CUDA driver-library discovery), `2759723` (experimental Volta route), `f770f4f` (isolated V100 operators), `efabb08` (Volta batched prefill), `81afc72` (CC7 smoke), and `8571d89` (P0.19b v7).
- P0.19b v6 correctly exposed a pathological adapter answer: question 8533 exhausted 4096 completion tokens after 2426.149 s, with 8742 final-content characters and no valid choice. No answer was scored.
- Protocol v7 now sends item-specific GBNF grammar restricting output to that question’s available choice letters; scorer validates availability and cap probe fails closed unless it returns a valid letter with `finish_reason=stop`. This is constrained multiple-choice evaluation, not free-form instruction-following.
- The v7 all-arm T5500 preflight passed at `192.168.0.203` on CPUs 0–5. Each arm returned one available choice under grammar and stopped normally (32.334 s Qwen4 base, 32.512 s Qwen4+Pi-Agent v2, 51.976 s Inkling). Adapter cap probe passed: valid available choice, `stop`, 2 completion tokens in 94.153 s; it was incorrect and is not a score. The full three-arm CPU pilot remains active under PID 442520 on CPUs 0–5 with telemetry PID 442521. At 11:17:57 UTC, the Pi-Agent v2 arm was integrity-validated at 100/100 and Qwen4 base at 42/100; Inkling has not started. Exact pinned runner and dataset hashes match, and all saved rows pass structural, answer-validity, normal-stop, correctness-flag, and zero-request-error checks; no score or partial-arm aggregate was computed. Sampled core temperatures were 66–74°C against an 80°C sensor high threshold. GPU0 remains at 0% / 14,855 MiB; GPU1 is idle. See [latest integrity snapshot](../history/evidence/2026-12-08-p0-19b-live-audit-111757Z.json). Pilot outputs are in `/home/mkinney/benchmarks/p0-19b-cpu-pilot-v7-20261208/output`.

## Hardware and safety

- T5500 is accessed by numeric IP only: `192.168.0.203`.
- GPU0 belongs to the user’s hosted service; do not stop or reconfigure it. It showed 14,855 MiB allocated and 0% utilization at the latest v7 check.
- GPU1 is the V100-SXM2 16 GiB target at PCI `0000:04:00.0`, UUID `GPU-027a17b6-6c89-5218-6011-b90f4980362d`, CC7.0. The experimental `gpu-volta` route is UUID-pinned and passes module, Q8/ternary operator, and Qwen3-0.6B Q8_0 model smoke checks, plus same-host CPU/GPU logits parity. Five same-prompt requests produced identical output. Timings remain provisional because CPUs 6–11 share physical cores with the active pilot on CPUs 0–5. See P2.13a/P2.13b evidence.
- The user authorizes bounded single-GPU1 testing under the configured 150 W limit. This run sampled 138.7 W maximum and 983 MiB VRAM; GPU1 returned idle afterward. The historical 188 W sample and unidentified physical PSU/carrier/cabling still block sustained stress and dual-GPU qualification. Do not raise the limit or touch GPU0. The normal sm_80 `gpu` build still rejects V100 CC7.0; the experimental route is Qwen3-only.
- P0.10 continues to gate RTX runtime use.

## Proven implementation and limits

- P1 has extensive deterministic scalar C and x86-64 assembly arithmetic validation for Inkling model-backed slices, including IQ3_XXS×Q8_K expert routes and connected FFN/convolution traces. These are bounded graph slices, not a full Inkling runtime.
- P1.438’s project-owned SSSE3 IQ2_XXS×Q8_K gate/up path passed interleaved parity/performance runs on both hosts; see its report and task evidence.
- No full Qwen4 inference path exists in `llm.asm`; upstream llama.cpp runs and model results are references only.
- Python tools are orchestration, artifact validation, benchmark, and analysis utilities. Production inference kernels/runtime are native C/assembly/PTX.

## Active gates

1. Archive and validate all three arms from the active 100-item CPU pilot; resume from committed evidence if T5500 reboots; report quality and performance per the pinned protocol and retain all raw evidence.
2. Complete the staged P1.439 T5500 runner parity/performance gate after the CPU pilot ends; artifacts and preflight evidence are recorded in [the staging report](../history/2026-12-08-p1-439-t5500-preflight.md).
3. Collect P0.7 physical/power evidence before sustained or dual-GPU V100 testing; keep GPU0 untouched.

P2.8/P2.9 now add a separate PTX6.0 `sm_70` module and host target. Qwen3-0.6B Q8_0 prefill/decode and same-host CPU/GPU logits parity pass on V100 GPU1; the normal sm_80 target remains unchanged. Qwen4 and Inkling remain unsupported by this runtime. The context-256 throughput median is 568.40 tok/s prefill / 483.78 tok/s decode, provisional pending a quiet-host rerun. See `docs/history/2026-12-08-p2-9-volta-model.md` and its raw evidence.

## Documentation authority

The normal GPU host checks selected-device capability and rejects V100 CC7.0 before loading the sm_80 module. The separate experimental Volta target uses a filtered sm_70 module and has passed Qwen3 model execution and same-host logits parity on GPU1. It is not a Qwen4/Inkling runtime and does not clear the sustained/dual-GPU safety gates. See `docs/history/2026-12-08-p2-9-volta-model.md`, `docs/history/2026-12-08-p2-7-volta-smoke.md`, `docs/history/2026-12-08-p2-8-volta-matvec.md`, and `docs/research/2026-12-08-volta-subset-implementation-audit.md`.

Use [task index](../TASKS.md), [phase checklists](../tasks/README.md), [feature matrix](../FEATURES.md), [roadmap](../ROADMAP.md), and [benchmark protocol](../benchmarks/README.md) for current status and requirements. The chronology archive is historical only.
