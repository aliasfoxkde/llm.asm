# Hardware gate status and decision options — 2026-12-20

**Status:** Decision document. Summarizes the two open hardware gates (P0.7, P0.10), their current evidence, and the options available to unblock or close them. No gate is closed by this document; each requires a user decision or physical action.

## P0.7 — T5500 V100 power qualification

### Current state

- GPU1 is V100-SXM2 16 GiB, UUID `GPU-027a17b6-6c89-5218-6011-b90f4980362d`, PCI `0000:04:00.0`, CC7.0.
- Configured power cap: 150 W on both cards.
- Sampled power across bounded tests: 154.78 W (DFlash2 reference), 156.20 W (P2.13k), 188 W (historical `dmon`). All exceed the configured cap.
- DMI exposes no Type 39 PSU record; PCI enumeration does not identify the carrier or auxiliary power routing.
- Dell T5500 references list an 875 W platform PSU, but the actual carrier/cabling is unverified.
- Bounded single-GPU1 tests are user-authorized; sustained stress and dual-GPU tests remain gated.

### What is blocking

Physical inspection is required. Remote queries cannot resolve the carrier model, PSU rating, or auxiliary-power routing. The power discrepancy (sampled > configured) suggests either a measurement artifact, a cap enforcement gap, or a physical power-path issue.

### Options

| Option | Action | Risk | Unblocks |
|---|---|---|---|
| **A. Physical inspection** | Inspect T5500 carrier, PSU label, and GPU auxiliary-power cabling. Record exact PSU model/wattage and carrier part number. | None (read-only) | P0.7 closure, then P2.10–P2.14, P3.9–P3.16, P4.6/P4.7 |
| **B. Accept bounded testing** | Declare bounded single-GPU1 tests under the existing 150 W cap as sufficient evidence. Document the power discrepancy as a known limitation. | Sustained/dual-GPU remain blocked; power samples above cap are unexplained | P2.13 regression tests, P3.6b traces, P4.5a CPU sweeps |
| **C. Raise power cap** | Authorize a higher cap (e.g., 200 W) after confirming PSU headroom. Re-run bounded tests to confirm stability. | Requires physical PSU verification first | P0.7 closure if PSU supports it |
| **D. Defer GPU lane** | Mark the T5500 GPU lane as experimental-only. Focus on CPU runtime (IR-01..IR-15) and Qwen3 GPU paths. | No V100 multi-GPU or expert residency work | Nothing new; avoids risk |

### Recommendation

**Option A (physical inspection)** is the only path that closes P0.7 with evidence. Options B–D are workarounds that leave the gate open. If physical inspection is not feasible soon, **Option D (defer GPU lane)** is the safest: the CPU runtime foundation (IR-01..IR-15) is hardware-free and unblocks P3.11–P3.16 without GPU work.

## P0.10 — RTX 5060 Ti runtime validation

### Current state

- The host previously documented as "fedora" (Intel i5-13600K, RTX 5060 Ti 16GB) is now Debian 13 on AMD Ryzen 7 5700U with no GPU.
- The i5-13600K P/E topology baseline is gone; P4.5b Fedora CPU sweep is inapplicable.
- A schema-valid refreshed hardware fingerprint is recorded in [evidence](../history/evidence/2026-12-16-p4-5b-hardware-fingerprint-swarmone.json).
- The RTX 5060 Ti is no longer present on the documented host.

### What is blocking

The hardware baseline changed. P0.10 cannot be validated on the current host because the RTX is gone. P4.5b (Fedora CPU tuning) is also inapplicable because the P/E topology no longer exists.

### Options

| Option | Action | Risk | Unblocks |
|---|---|---|---|
| **A. Accept hardware change** | Update baseline documentation to reflect the new host. Mark P0.10 and P4.5b as "blocked: hardware changed" with the refreshed fingerprint as evidence. | No RTX validation possible on current host | Documentation accuracy; P4.5b closure as inapplicable |
| **B. Identify new RTX host** | Locate or provision a machine with an RTX 5060 Ti (or compatible CC12.0 GPU). Re-run P0.10 runtime smoke. | Requires hardware acquisition | P0.10 closure, P2.3–P2.6, P3.5–P3.6 RTX parity |
| **C. Deprecate RTX lane** | Mark the RTX/PTX lane as deprecated for this project. Focus on CPU and V100 paths. | No RTX support claims | Nothing new; simplifies scope |

### Recommendation

**Option A (accept hardware change)** is the immediate action: update documentation to reflect reality. **Option C (deprecate RTX lane)** is the strategic choice if no RTX host is available: the project's validated GPU path is the V100 (CC7.0), and the RTX lane adds scope without hardware. **Option B** is only viable if an RTX host is actually available.

## Interaction with the Inkling runtime foundation

The Inkling runtime foundation (IR-01..IR-15) is **CPU-only** and does not require P0.7 or P0.10 clearance. It can proceed immediately regardless of the hardware gate decisions. The hardware gates block GPU expert residency (P3.11–P3.16), multi-GPU (P2.11–P2.12), and RTX parity (P3.5–P3.6), but not the CPU runtime.

## Next action

1. **User decision required** on P0.7 options (A–D) and P0.10 options (A–C).
2. **Hardware-free work proceeds** with IR-01 (confirm graph order) regardless of gate decisions.
3. **Documentation update** for P0.10 hardware change can proceed immediately (Option A).
