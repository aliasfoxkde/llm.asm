# 2026-12-14 gate refresh — Fedora P0.10/P4.5b and T5500 P0.7

**Observed:** 2026-12-14 ~00:40 UTC, read-only passive queries. No project workload launched; no process, GPU allocation, cap or setting changed.

## Fedora (`192.168.1.202`) — P0.10 and P4.5b remain blocked

- RTX 5060 Ti (UUID `GPU-9b9761ed-3e79-ef75-167b-10d3a905532f`): 61–100% utilization across samples, 15,126/16,311 MiB allocated, 48.76–65.21 W, 57–74°C.
- The occupying process is the user's `basalt` (PID 3090397): 646% CPU, 22.8 GB RSS, running since Dec 13.
- Host load average 22.62; 7.3 GB RAM available.
- Conclusion: no idle RTX window and no quiet CPU window. P0.10 runtime smoke and the P4.5b Fedora thread/affinity sweep remain blocked. Retry only after `basalt` exits and a fresh preflight shows adequate free CPU/RAM.

## T5500 (`192.168.0.203`) — P0.7 physical evidence remains the gate

- GPU0 (UUID `GPU-cdc2564a-...`): user-hosted `llama-server` (PID 1428129), 14,887 MiB, 66% utilization, 90.82 W, 73°C. Untouched.
- GPU1 (UUID `GPU-027a17b6-6c89-5218-6011-b90f4980362d`): idle, 0 MiB, 0%, 24.96 W, 41°C. Configured cap 150.00 W on both cards.
- Host load average 1.84; 90 GB RAM available.
- Conclusion: GPU1 is available for bounded single-GPU1 tests under the existing cap, but P0.7 remains open because the carrier/PSU/cabling physical-integration evidence is unresolved (requires physical inspection, not remote queries). P2.6 and everything gated behind P0.7/P0.10 (P2.10–P2.14, P3.x runtime bindings, P4.6/P4.7, P0.19b.3) remain blocked.

## Task impact

No open task became actionable from this refresh. The remaining open set (P0.7, P0.10, P0.11, P0.19b/.3, P2.3–P2.6, P2.10–P2.14, P3.5–P3.16, P4.5–P4.8, P4.13, P4.14, P5.7/.7b, P7.18) is blocked by physical inspection, occupied GPUs, missing Inkling/Qwen4 runtime call sites, frozen v1 config contract, or human review.
