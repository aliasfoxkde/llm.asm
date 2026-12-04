# P0 — Source, hardware, model and baseline inventory

**Phase status:** accepted with explicit blockers (P0.8 topology capture and P0.13 tensor cross-check now complete; P0.11a adds an upstream Inkling CPU reference baseline, while `llm.asm` Inkling support, physical V100 safety, RTX runtime and full target regression remain blocked)
**Purpose:** establish what code, hardware, model artifacts and test baselines actually exist before implementation begins.  
**Depends on:** none.  
**Primary output:** a reproducible P0 inventory report under `docs/history/` or a dated `docs/knowledge/` record, linked below.

## Checklist

- [x] **P0.1 — Confirm repository state.** Captured initial clean `main` state, requested branch, fast-forwarded remote advancement and resulting tracked/untracked state without cleaning unknown work.
  **Evidence:** [repository snapshot](../history/evidence/2026-12-04-p0-repository-state.txt), [P0 report](../history/2026-12-04-p0-source-hardware-model-baseline.md).
- [x] **P0.2 — Pin source remotes.** Corrected remote mapping, fetched tags and recorded exact heads; no source merge was made.
  **Evidence:** [repository snapshot](../history/evidence/2026-12-04-p0-repository-state.txt).
- [x] **P0.3 — Map source ancestry and divergence.** Recorded merge base, file delta, overlapping paths and PTX-specific components.
  **Evidence:** [P0 lineage section](../history/2026-12-04-p0-source-hardware-model-baseline.md#1-repository-lineage).
- [x] **P0.4 — Capture Fedora CPU inventory.** Recorded CPU model/stepping, hybrid topology, runtime ISA flags, allowed CPUs, NUMA, kernel, toolchain and memory.
  **Evidence:** [Fedora manifest](../history/evidence/2026-12-04-fedora-manifest.json), [raw discovery](../history/evidence/2026-12-04-fedora-p0-discovery.txt), [CPU topology](../history/evidence/2026-12-04-fedora-p0-cpu-topology.txt).
- [x] **P0.5 — Capture Fedora GPU/platform inventory.** Recorded device IDs, CC, VRAM, driver, PCIe link, BAR1, observed clocks/thermals/power/utilization, CUDA Driver API, and busy-state blocker.
  **Evidence:** [Fedora manifest](../history/evidence/2026-12-04-fedora-manifest.json), [PCIe/BAR1 output](../history/evidence/2026-12-04-fedora-p0-pcie-memory.txt).
- [x] **P0.6 — Capture T5500 CPU/RAM/OS inventory.** Follow-up read-only DMI access identified six 16 GB DDR3 registered ECC DIMMs at 1066 MT/s, totaling 96 GB. Serial numbers and asset tags were excluded from the evidence.
  **Evidence:** [P0 inventory follow-up](../history/2026-12-04-p0-t5500-inventory-followup.md), [updated T5500 manifest](../history/evidence/2026-12-04-t5500-manifest.json), [sanitized follow-up inventory](../history/evidence/2026-12-04-t5500-p0-followup-inventory.txt).
- [ ] **P0.7 — Validate T5500 physical GPU safety — blocked.** Exact V100 SXM2 modules are identified. Live DMI does not expose the installed PSU model or SMBIOS power-supply record; PCI enumeration does not identify the carriers or auxiliary power routing. Dell's T5500 references list an 875 W platform PSU and up to 150 W per graphics slot; NVIDIA specifies 300 W/passive cooling for each SXM2 module. A 2026-12-04 22:06 UTC lock-held passive query also found a `llama-server` process reserving about 14.8 GiB on each V100 despite 0% reported utilization. This process was not started or stopped by this work. These references and a software 150 W GPU power limit do not establish this system's carrier, cables, PSU, slot wiring, chassis fit or cooling. No stress test was run.
  **Unblock:** identify the installed PSU and carrier parts, verify their documented electrical/thermal ratings and physical wiring/airflow, then obtain a qualified review; only then consider runtime after all V100 memory is free. **Evidence:** [live DMI/PCI tree](../history/evidence/2026-12-04-t5500-p0-7-dmi-topology.txt), [latest passive V100 gate sample](../history/evidence/2026-12-04-t5500-p0-7-gate-check.txt), [vendor-backed safety research](../research/2026-12-04-t5500-v100-sxm2-safety.md), [P0 safety section](../history/2026-12-04-p0-source-hardware-model-baseline.md#3-t5500-manifest-and-safety-gate).
- [x] **P0.8 — Capture T5500 GPU topology.** Both PCI IDs, CC, current/max PCIe link, peer capability in both directions, UUIDs, 16 GiB BAR1 apertures and used/free telemetry are recorded. Current topology reports PHB between devices; NVLink links are explicitly observed inactive. The previous NVML mismatch is superseded by a read-only refresh showing library and loaded module both at 580.196.07.
  **Evidence:** [updated T5500 manifest](../history/evidence/2026-12-04-t5500-manifest.json), [topology refresh](../history/evidence/2026-12-04-t5500-p0-topology-refresh.txt), [passive follow-up inventory](../history/evidence/2026-12-04-t5500-p0-followup-inventory.txt), [original discovery](../history/evidence/2026-12-04-t5500-p0-discovery.txt).
- [x] **P0.9 — Build current CPU baseline on Fedora.** Unchanged CPU target built and binary SHA recorded.
  **Evidence:** [CPU build log](../history/evidence/2026-12-04-fedora-p0-cpu-build.txt).
- [ ] **P0.10 — Build and smoke-test current RTX path — blocked for runtime.** GPU executable linked successfully. The latest nonblocking lock-held sample at 2026-12-04 16:06:14 CDT found 99% utilization and 15,015/16,311 MiB allocated. The project lock was available, but the device was not idle.
  **Unblock:** retry only after the RTX is idle, while holding the repository GPU lock. **Evidence:** [GPU build](../history/evidence/2026-12-04-fedora-p0-gpu-build.txt), [latest inventory](../history/evidence/2026-12-04-fedora-p2-2-gpu-inventory.json), [latest lock-held gate sample](../history/evidence/2026-12-04-fedora-p0-10-gate-check.txt), [initial GPU capture](../history/evidence/2026-12-04-fedora-p0-pcie-memory.txt).
- [x] **P0.11a — Run a pinned upstream Inkling CPU reference baseline.** On the actual T5500, official llama.cpp v1.1.0 loaded the pinned IQ3_S artifact and completed a three-repetition, one-thread CPU prefill/decode benchmark with AVX disabled. This establishes a runnable upstream reference only; it does not add Inkling support to `llm.asm`.
  **Evidence:** [P0.11a report](../history/2026-12-04-p0-11-inkling-reference-baseline.md), [run manifest](../history/evidence/2026-12-04-t5500-inkling-reference-baseline.json), [raw results](../history/evidence/2026-12-04-t5500-inkling-bench-runs.jsonl), [build/runtime hashes and flags](../history/evidence/2026-12-04-t5500-inkling-build-runtime.txt).
- [ ] **P0.11 — Establish existing regression baseline — blocked for full target coverage and `llm.asm` Inkling runtime.** Fedora CPU has the pinned Qwen3-0.6B Q8 build/math, 16 server-response tests, four token goldens, 27 KV snapshot checks, 470 loader-corruption cases, one-chunk WikiText score and decode smokes. The audited T5500 SAFE_CPU Q8 path has repeated Qwen3 decode and logits-parity evidence against same-commit Fedora AVX2. P0.11a now shows upstream llama.cpp can run pinned Inkling IQ3_S on T5500 CPU, and P0.15a shows the upstream reference can load the pinned GGUF Pi adapter; `llm.asm` still has no Inkling2Loop or adapter execution path, semantic quality validation remains absent, RTX/PTX remains blocked by occupancy, and the V100 safety gate remains closed.
  **Unblock:** implement and validate an Inkling2Loop path in `llm.asm` against pinned model behavior; run RTX/PTX only when the RTX is idle under the repository GPU lock, or T5500 V100 work only after its physical safety gate is independently cleared and no other process is using its memory. **Evidence:** [SAFE_CPU dispatch and inference](../history/2026-12-04-p1-5e1-safe-dispatch.md), [Qwen3 CPU build/math](../history/evidence/2026-12-04-fedora-qwen3-06b-cpu-build-math-retry.txt), [server tests](../history/evidence/2026-12-04-fedora-qwen3-06b-server-tests.txt), [combined regression](../history/evidence/2026-12-04-fedora-qwen3-06b-combined-regress.txt), [loader fuzz](../history/evidence/2026-12-04-fedora-qwen3-06b-loader-fuzz.txt), [WikiText quality check](../history/evidence/2026-12-04-fedora-qwen3-06b-wikitext-ppl.txt), [decode smoke](../history/evidence/2026-12-04-fedora-qwen3-06b-decode-smoke.txt), [missing-model negative test](../history/evidence/2026-12-04-fedora-snapshot-missing-model-negative.txt), [machine-readable CPU baseline](../history/evidence/2026-12-04-fedora-qwen3-06b-baseline-manifest.json), [latest GPU gate refresh](../history/2026-12-04-gpu-gate-refresh.md).
- [x] **P0.12 — Pin model artifacts.** Exact source model, adapter, tokenizer/template and quantized candidates are pinned by immutable revisions/hashes/licensing; local unknown IQ3_XS provenance is explicitly separated. No weights were committed.
  **Evidence:** [model manifest](../history/evidence/2026-12-04-inkling-model-manifest.json).
- [x] **P0.13 — Inventory model tensors.** Python `gguf` 0.19.0 inventory was cross-checked with llama.cpp/ggml's generic C API parser, which reads GGUF metadata without requiring architecture dispatch. All 724 names, shapes, type IDs, absolute offsets and byte sizes match; GGUF v3, 32-byte alignment, data offset, architecture and count were captured. This is a metadata check, not model runtime validation.
  **Evidence:** [Python tensor inventory](../history/evidence/2026-12-04-t5500-inkling-iq3xs-tensors.json), [C API cross-check summary](../history/evidence/2026-12-04-p0-13-gguf-crosscheck-summary.txt), [C API TSV](../history/evidence/2026-12-04-p0-13-t5500-gguf-c-api.tsv), [reproducible comparator](../../scripts/check_gguf_crosscheck.py), [model-loader architecture rejection](../history/evidence/2026-12-04-t5500-llama-cpu-parser-check.txt).
- [x] **P0.14 — Verify architecture and routing.** Exact config metadata records dimensions, experts/top-k, no shared experts, loop boundaries/pass count and context; primary model card confirms parameter summary. Runtime load remains unverified.
  **Evidence:** [model manifest](../history/evidence/2026-12-04-inkling-model-manifest.json), [architecture section](../history/2026-12-04-p0-source-hardware-model-baseline.md#5-model-adapter-and-lookup-inventory).
- [x] **P0.15 — Inventory Pi adapter.** Pinned config, target families, rank/scaling, F32 precision and all 192 tensor names/shapes recorded. Source metadata establishes model-family compatibility; `llm.asm` runtime loading remains untested. The separate upstream reference check is P0.15a.
  **Evidence:** [model manifest](../history/evidence/2026-12-04-inkling-model-manifest.json), [adapter tensor inventory](../history/evidence/2026-12-04-inkling-pi-vllm-adapter-tensors.json).
- [x] **P0.15a — Test Pi GGUF adapter on an upstream CPU reference.** The pinned GGUF LoRA loaded with the pinned IQ3_S base and completed bounded one-thread CPU inference on the T5500 in llama.cpp v1.1.0. The short output is not a quality result, and `llm.asm` does not support this adapter/model path.
  **Evidence:** [P0.15a report](../history/2026-12-04-p0-15a-pi-adapter-reference-validation.md), [run manifest](../history/evidence/2026-12-04-t5500-inkling-pi-adapter-reference.json), [192-tensor adapter load proof](../history/evidence/2026-12-04-t5500-inkling-pi-adapter-loader-proof.txt), [successful completion](../history/evidence/2026-12-04-t5500-inkling-adapter-completion.txt), [initial template failure](../history/evidence/2026-12-04-t5500-inkling-adapter-attempt1.txt).
- [x] **P0.16 — Inventory n-gram/PLE/Engram assets.** No trained lookup-table tensors were found in the selected local GGUF. The current repository has no prompt-lookup runtime cache implementation; the separate DFlash/DsparK GGUF is not a trained lookup table or Pi adapter.
  **Evidence:** [GGUF tensor inventory](../history/evidence/2026-12-04-t5500-inkling-iq3xs-tensors.json), [P0 model section](../history/2026-12-04-p0-source-hardware-model-baseline.md#5-model-adapter-and-lookup-inventory).
- [x] **P0.17 — Verify normal Linux execution separately.** Confirmed a standard Linux user-process CLI and documented invocation; bare-metal OS is a separate Make target.
  **Evidence:** [runtime usage output](../history/evidence/2026-12-04-fedora-p0-linux-run-flow.txt), [inference README](../../01-qwen3-inference/README.md).
- [x] **P0.18 — Publish P0 decision report.** Facts, unsupported paths, explicit blockers, evidence and next task are summarized above.
  **Acceptance:** all preceding items are done or explicitly blocked with reason and unblock condition; no unknown is silently represented as supported. **Met.**

## Required report structure

1. Repository lineage and pinned SHAs.
2. Fedora manifest.
3. T5500 manifest and physical safety decision.
4. Existing build/test baseline.
5. Model, GGUF, adapter and table inventory.
6. Supported/unsupported/blocked capability matrix.
7. Risks, decisions and next actionable tasks.

## References

- [Hardware and source architecture](../research/2026-12-03-heterogeneous-memory-residency.md)
- [CPU/GPU research](../research/2026-12-03-cpu-quant-hybrid.md)
- [Detailed implementation plan](../planning/2026-12-03-inkling-cpu-gpu-quant-autotune.md)
- [Benchmark protocol](../benchmarks/README.md)
- [Agent workflow](../instructions/AI-WORKFLOW.md)
