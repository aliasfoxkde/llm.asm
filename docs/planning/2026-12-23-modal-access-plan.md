# Modal Cloud Access Plan

**Date:** 2026-12-23 · **Status:** planned, awaiting access · **Purpose:** define how to use Modal when access is restored, maximizing value per dollar and avoiding waste.

## Context

The user maintains a separate llama.cpp fork with Modal cloud benchmarks
(see [ROADMAP.md](../ROADMAP.md) external benchmark context):

| Platform | Configuration | Reported result |
|---|---|---|
| Modal, single H100 | 8 concurrent sessions | >1,050 tok/s aggregate |
| Modal, single H200 | 8 concurrent sessions | ~1,340 tok/s aggregate |
| Modal, RTX PRO 6000 | Same comparison | Lower than H100/H200 |
| Modal H100/H200 | Prefill | ~29k (unit/workload definition pending) |

These are **comparative context only** — not llm.asm results, not to be
copied into llm.asm performance claims.

## Why Modal matters for this project

1. **RTX-class parity without owning hardware.** The Fedora RTX 5060 Ti
   (CC 12.0) is blocked by P0.10 (infra host). Modal offers rentable
   CC 8.0–12.0 GPUs for bounded validation windows.
2. **Scale-out validation.** P2.11/P2.12 (per-GPU workers, partitioning)
   need multi-GPU execution evidence. Modal can provision 2–8 GPUs on
   demand for a few hours instead of buying hardware.
3. **Qwen4/Inkling large-model runs.** 35B-class models need 40+ GB VRAM;
   the T5500's 2×16 GB is marginal. Modal H100/H200 (80/141 GB) can run
   full-precision or larger-quant variants for quality comparison.
4. **CI/CD burst capacity.** Long benchmark suites (P7, P4 sweeps) can run
   on Modal instead of occupying local hosts.

## Access requirements (to confirm when access returns)

- [ ] Modal account/project ID and API token.
- [ ] Available GPU types (H100, H200, A100, RTX PRO 6000, L40S?).
- [ ] Credit/budget limit and billing model (per-second? per-minute?).
- [ ] Region/availability constraints.
- [ ] Whether the existing llama.cpp fork's Modal configs are reusable.
- [ ] Network egress rules (can the Modal container reach the NAS/LAN?).

## Planned usage (priority order)

### 1. RTX parity validation window (P0.10 unblock path)

**Goal:** establish CC 12.0 (Blackwell) execution evidence without waiting
for the Fedora RTX to free up.

- Provision one RTX PRO 6000 or equivalent CC 12.0 GPU for a 2-hour window.
- Build and run the project's PTX/CUDA path (currently targets CC 8.0;
  verify CC 12.0 compatibility or recompile).
- Run the pinned Qwen3-0.6B Q8_0 route; compare against T5500 Volta and
  Fedora CPU baselines.
- Record: build flags, throughput, parity, power, cost.

**Estimated cost:** 2 h × RTX PRO 6000 rate (confirm when access returns).

### 2. Multi-GPU partitioning evidence (P2.11/P2.12)

**Goal:** measured per-GPU execution and interconnect benefit.

- Provision 2× same-GPU (e.g., 2× H100 or 2× A100) for a 3-hour window.
- Run the existing `benchmark_gpu_peer_transfer.py` (P2.10 tool, ready).
- Run bounded per-GPU workers with independent queues.
- Measure partitioned vs single-GPU throughput for a 7B-class model.

**Estimated cost:** 3 h × 2-GPU rate.

### 3. Qwen4 large-model quality comparison (P0.19b extension)

**Goal:** run Qwen4-35B-A3B at higher precision than the T5500's IQ3_XXS
allows, for quality-ceiling comparison.

- Provision one H100 80GB or H200 141GB for a 4-hour window.
- Run the ISTA IQ3_XXS checkpoint (already staged) plus a Q8_0 or BF16
  variant if memory permits.
- Compare constrained-choice accuracy against the CPU pilot (49/100 base,
  49/100 Pi-Agent).

**Estimated cost:** 4 h × H100 rate.

### 4. Benchmark suite burst (P7/P4)

**Goal:** run long benchmark suites off-host.

- Package the benchmark harness (Dockerfile or Modal function).
- Run P7.15 CPU baselines, P4 sweeps, and regression suites on Modal
  spot/preemptible instances where available.
- Collect results as evidence artifacts; no local host time consumed.

## Cost-control rules

1. **Never leave a Modal function running idle.** Every provisioned GPU
   gets a hard timeout (default 4 h, extend only with justification).
2. **Prefer spot/preemptible** for non-critical sweeps; accept failures
   and retry.
3. **Record cost per experiment** in the evidence manifest (GPU-hours ×
   rate).
4. **Batch experiments** into single windows rather than multiple short
   sessions (startup overhead).
5. **No persistent Modal volumes** for model weights unless the transfer
   cost is justified; prefer streaming from the NAS or re-downloading.

## Integration with local workflow

- Modal runs produce evidence artifacts in the same format as local runs
  (JSON manifests, raw logs, checksums).
- The `scripts/` verification suite validates Modal-produced artifacts
  identically to local ones.
- Results feed the same `docs/history/` and `docs/knowledge/baselines.md`
  pipeline.

## Open questions (resolve when access returns)

1. Can Modal containers reach `192.168.0.x` (NAS, Fedora, T5500)? If not,
   model weights must be uploaded or re-downloaded.
2. What is the actual per-GPU-hour cost for each available type?
3. Is there a credit limit or spending cap?
4. Can we reuse the llama.cpp fork's existing Modal configuration?
5. What is the startup time (image pull, model download) per GPU type?

## First session checklist (when access is granted)

1. Confirm account, token, available GPU types, and pricing.
2. Run a 5-minute smoke test on the cheapest available GPU.
3. Record startup time, throughput, and cost.
4. Decide which of the four planned usage windows to execute first.
5. Execute one window end-to-end, produce evidence, tear down.
