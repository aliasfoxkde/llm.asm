# P0 — Source, hardware, model and baseline inventory

**Phase status:** accepted with explicit blockers (P0.18 decision report complete; T5500 SAFE_CPU Qwen3 baseline added; Inkling/GPU/runtime and independent-parser gates remain blocked)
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
- [ ] **P0.7 — Validate T5500 physical GPU safety — blocked.** Exact V100 SXM2 modules are identified, but carrier, auxiliary power, PSU, cabling, slot wiring, chassis fit and cooling are not. T5500 slot power documentation (up to 150 W) does not establish safe 300 W SXM2 integration. No stress test was run.
  **Unblock:** establish exact physical platform integration and electrical/thermal ratings. **Evidence:** [P0 safety section](../history/2026-12-04-p0-source-hardware-model-baseline.md#3-t5500-manifest-and-safety-gate).
- [ ] **P0.8 — Capture T5500 GPU topology — partially blocked.** Both PCI IDs, CC, negotiated/max link, CUDA peer capability, per-device UUIDs and 16 GiB BAR1 aperture sizes are captured. Broken NVML still prevents BAR1 used/free telemetry; NVLink status remains unknown.
  **Unblock:** repair driver/library compatibility or find a validated read-only alternative for usage and NVLink telemetry. **Evidence:** [updated T5500 manifest](../history/evidence/2026-12-04-t5500-manifest.json), [passive follow-up inventory](../history/evidence/2026-12-04-t5500-p0-followup-inventory.txt), [original discovery](../history/evidence/2026-12-04-t5500-p0-discovery.txt), [NVML query](../history/evidence/2026-12-04-t5500-p0-gpu-query.txt).
- [x] **P0.9 — Build current CPU baseline on Fedora.** Unchanged CPU target built and binary SHA recorded.
  **Evidence:** [CPU build log](../history/evidence/2026-12-04-fedora-p0-cpu-build.txt).
- [ ] **P0.10 — Build and smoke-test current RTX path — blocked for runtime.** GPU executable linked successfully, but at observation time the GPU was at 100% utilization and near full memory, and the project GPU lock was absent.
  **Unblock:** retry after GPU is idle and under the repository GPU lock. **Evidence:** [GPU build](../history/evidence/2026-12-04-fedora-p0-gpu-build.txt), [busy telemetry](../history/evidence/2026-12-04-fedora-p0-pcie-memory.txt).
- [ ] **P0.11 — Establish existing regression baseline — blocked for full target coverage.** The Fedora CPU path is covered with a pinned Qwen3-0.6B Q8 fixture: build/math, all 16 server-response tests, four deterministic token goldens, 27 KV snapshot checks, 470 loader-corruption cases, a one-chunk WikiText score and decode smokes. The audited SAFE_CPU Q8 executable has now run on the actual T5500 X5675, with repeated decode and logits-parity evidence against the same-commit Fedora AVX2 path. This remains Qwen3-only, not Inkling runtime validation. RTX/PTX remains blocked by GPU occupancy and missing lock, and the T5500 V100 safety gate remains closed.
  **Unblock:** establish a compatible runnable Inkling artifact for model validation; run RTX/PTX only when the RTX is idle under the repository GPU lock, or T5500 V100 work only after its physical safety gate is independently cleared. **Evidence:** [SAFE_CPU dispatch and inference](../history/2026-12-04-p1-5e1-safe-dispatch.md), [Qwen3 CPU build/math](../history/evidence/2026-12-04-fedora-qwen3-06b-cpu-build-math-retry.txt), [server tests](../history/evidence/2026-12-04-fedora-qwen3-06b-server-tests.txt), [combined regression](../history/evidence/2026-12-04-fedora-qwen3-06b-combined-regress.txt), [loader fuzz](../history/evidence/2026-12-04-fedora-qwen3-06b-loader-fuzz.txt), [WikiText quality check](../history/evidence/2026-12-04-fedora-qwen3-06b-wikitext-ppl.txt), [decode smoke](../history/evidence/2026-12-04-fedora-qwen3-06b-decode-smoke.txt), [missing-model negative test](../history/evidence/2026-12-04-fedora-snapshot-missing-model-negative.txt), [machine-readable CPU baseline](../history/evidence/2026-12-04-fedora-qwen3-06b-baseline-manifest.json).
- [x] **P0.12 — Pin model artifacts.** Exact source model, adapter, tokenizer/template and quantized candidates are pinned by immutable revisions/hashes/licensing; local unknown IQ3_XS provenance is explicitly separated. No weights were committed.
  **Evidence:** [model manifest](../history/evidence/2026-12-04-inkling-model-manifest.json).
- [ ] **P0.13 — Inventory model tensors — blocked on independent cross-check.** A complete machine-readable inventory of the local IQ3_XS GGUF was extracted with Python `gguf` 0.19.0. Installed llama.cpp independently rejected the model architecture before tensor enumeration, so its inventory could not be cross-checked.
  **Unblock:** obtain an independent reader supporting `inkling2_loop` and compare names, dimensions, offsets, byte counts, alignment and type IDs. **Evidence:** [tensor inventory](../history/evidence/2026-12-04-t5500-inkling-iq3xs-tensors.json), [llama.cpp parser result](../history/evidence/2026-12-04-t5500-llama-cpu-parser-check.txt).
- [x] **P0.14 — Verify architecture and routing.** Exact config metadata records dimensions, experts/top-k, no shared experts, loop boundaries/pass count and context; primary model card confirms parameter summary. Runtime load remains unverified.
  **Evidence:** [model manifest](../history/evidence/2026-12-04-inkling-model-manifest.json), [architecture section](../history/2026-12-04-p0-source-hardware-model-baseline.md#5-model-adapter-and-lookup-inventory).
- [x] **P0.15 — Inventory Pi adapter.** Pinned config, target families, rank/scaling, F32 precision and all 192 tensor names/shapes recorded. Compatibility is source-metadata verified; runtime loading is explicitly untested.
  **Evidence:** [model manifest](../history/evidence/2026-12-04-inkling-model-manifest.json), [adapter tensor inventory](../history/evidence/2026-12-04-inkling-pi-vllm-adapter-tensors.json).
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
