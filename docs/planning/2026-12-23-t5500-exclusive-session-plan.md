# T5500 Exclusive-Use Session Plan

**Date:** 2026-12-23 · **Status:** ready to execute · **Owner:** agent session

## Purpose

The T5500 (192.168.0.203) draws ~500 W idle and has been powered on for days
without productive use. This plan makes the next power-on a **bounded,
exclusive, fully-scripted session** that completes the maximum number of
hardware-gated tasks, then powers the box off immediately.

## Hardware facts (verified, from memory/current-state.md)

| Item | Value |
|---|---|
| Host | Dell Precision T5500, Intel Xeon X5675 (6C/12T, no AVX), 96 GB RAM |
| GPUs | 2× Tesla V100-SXM2-16GB (CC 7.0), PCI `10de:1db1` |
| GPU0 | User-hosted service (~14.9 GiB allocated) — **never touch** |
| GPU1 | UUID `GPU-027a17b6-6c89-5218-6011-b90f4980362d`, idle, 150 W cap |
| Access | `ssh t5500` (192.168.0.203, user mkinney) |
| Lock | `~/LLM/.gpu.lock` (shared, flock) |
| Services | `t5500-openai-frontdoor`, `t5500-turbo-gpu0`, `t5500-turbo-gpu1` |
| Power | ~500 W idle; 150 W configured GPU cap; historical 188 W sample unreconciled (P0.7) |

## Session protocol

### Phase 0 — Power-on and verification (5 min)

1. User powers on the T5500.
2. `python3 scripts/t5500_session.py status` — confirm reachability, GPU state,
   services, lock.
3. `python3 scripts/t5500_session.py acquire --session-id <id>` — stop
   background services, snapshot state, take the lock, write the manifest.

### Phase 1 — P0.7 power qualification (30 min, highest priority)

The single biggest blocker. Everything else (P0.19b.3, P2.6, P4.6, P4.14)
waits on this.

1. **Passive baseline:** 10 minutes idle, sample `nvidia-smi dmon` every 2 s.
   Record idle power draw per GPU.
2. **Bounded load test (GPU1 only):** run the pinned Qwen3-0.6B Q8_0 Volta
   route (`build/asm-llm-gpu-volta`, UUID-pinned, `taskset -c 6-11`,
   `CUDA_VISIBLE_DEVICES=GPU-027a…`) for 5 minutes at full decode.
   Sample power every 1 s via `nvidia-smi dmon -s p`.
3. **Threshold analysis:** compare samples against the 150 W configured cap
   and the historical 188 W exceedance. Record max/mean/p95.
4. **Decision:** if max ≤ 150 W across the full window, P0.7 bounded-use
   evidence is complete for GPU1. If exceedance recurs, record it as P0.7
   evidence and stop — do not raise the cap.
5. **Dual-GPU stress:** NOT authorized. Skip.

Evidence: `docs/history/evidence/<date>-p0-7-power-qualification/`.

### Phase 2 — P2.6 V100 readiness confirmation (10 min)

If Phase 1 passes: confirm driver 580.196.07, CC 7.0 execution, and record
the readiness statement. P2.6 closes for GPU1.

### Phase 3 — P0.19b.3 GPU matched comparison (60 min)

Run the matched Qwen4 comparison on GPU1 (upstream llama.cpp, ISTA IQ3_XXS,
UUID-pinned):
- Base vs Pi-Agent adapter, constrained-choice grammar (v7 protocol).
- 100-item pilot if time permits; otherwise 25-item subset with clear
  labeling.
- Record throughput, power, memory, parity.

### Phase 4 — P4.6 GPU axis tuning (45 min)

Bounded GPU search on GPU1 using the existing `bounded_gpu_calibration.py`
adapter (already validated in P4.9b.3):
- Batch size, KV cache variants, thread count.
- 3× 9-probe searches within 60 s budgets.
- Record selected configuration and parity.

### Phase 5 — P4.14 DFlash2 reference extension (30 min, optional)

If time remains: extend the DFlash2 Q4_0/Q8_0 draft comparison with
representative prompts and repeats (the compatibility proof exists; this
adds quality-suite evidence).

### Phase 6 — Release and power-off (5 min)

1. `python3 scripts/t5500_session.py release --session-id <id>` — verify
   GPU1 idle, release lock, finalize manifest.
2. Confirm all evidence files written.
3. **User powers off the T5500.**

## Electricity budget

| Phase | Est. duration | Est. avg power |
|---|---|---|
| 0–2 | 45 min | ~500 W (idle + light) |
| 3–5 | 135 min | ~550–600 W (GPU load) |
| **Total** | **~3 h** | **~1.6 kWh** |

Compare: the box has been idle for days at ~500 W = ~12 kWh/day wasted.
A 3-hour session costs less than 20 minutes of idle waste.

## Abort criteria (watchdog)

- GPU1 power > 170 W sustained (10 s) → abort, record evidence.
- GPU1 temperature > 85 °C → abort.
- Any GPU0 process disturbed → abort immediately.
- SSH unreachable mid-session → stop work, do not retry blindly.

## What this session does NOT do

- Touch GPU0 or its service.
- Raise the power limit.
- Run dual-GPU stress or sustained >150 W loads.
- Install new software on the T5500.
- Leave the box powered on after the session.

## Scripts

- `scripts/t5500_session.py` — acquire/status/release/watchdog (built 2026-12-23).
- `scripts/bounded_gpu_calibration.py` — existing GPU search adapter (P4.9b.3).
- `scripts/gpu_inventory.py` — existing read-only device report.

## Task coverage when complete

| Task | Status after session |
|---|---|
| P0.7 | Bounded GPU1 evidence complete (if ≤150 W); stress/dual-GPU still gated |
| P2.6 | GPU1 readiness confirmed |
| P0.19b.3 | GPU matched comparison run (subset or full) |
| P4.6 | GPU axis tuning measured |
| P4.14 | Extended reference evidence (optional) |
| P2.3/P2.4/P2.5 | Still blocked (RTX/Fedora infra) |
| P3.x | Still blocked (runtime seams) |
