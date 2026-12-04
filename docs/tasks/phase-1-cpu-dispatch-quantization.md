# P1 — CPU portability, dispatch and quantization

**Phase status:** doing (P1.1–P1.3 complete; P1.4 next)
**Prerequisites:** P0.18 accepted the inventory with unresolved target-specific items explicitly blocked; exact source and model formats are pinned.
**Primary output:** safe CPU execution and independently validated quantization paths on both CPU generations.

## Checklist

- [x] **P1.1 — Define safe baseline ISA.** The audited P0 binary had no runtime dispatch or CPUID/OSXSAVE/XGETBV check. Startup argument parsing already contained VEX instructions, and linked kernels contained AVX2, FMA3 and F16C. The current CPU floor is x86-64 with AVX2 + FMA3 + F16C and OS-enabled XMM/YMM state; SSE4.2 alone is insufficient. `FAST_Q8=0` is not a safe fallback because it retains AVX2/FMA and FP16 scale conversion. P1.2 now reports CPU features; P1.3 must still gate inference before optimized code. No X5675 execution was attempted.
  **Evidence:** [P1.1 audit report](../history/2026-12-04-p1-1-safe-isa-audit.md), [Fedora object/binary audit](../history/evidence/2026-12-04-p1-1-fedora-isa-audit.txt).
- [x] **P1.2 — Implement CPU feature discovery.** `cpu_detect` records vendor/family/model, SSE4.2, AVX, AVX2, FMA, F16C, OSXSAVE and XCR0-enabled AVX state. `--cpu-info` reports the facts and compatible kernel family. Nine deterministic mocked CPUID/XCR0 cases and live Fedora output pass. Feature discovery is not yet an inference guard; P1.3 owns safe dispatch.
  **Evidence:** [P1.2 report](../history/2026-12-04-p1-2-cpu-feature-discovery.md), [mock/live test output](../history/evidence/2026-12-04-p1-2-final-build-info.txt), [instruction-safety audit](../history/evidence/2026-12-04-p1-2-isa-safety-audit.txt).
- [x] **P1.3 — Isolate optimized kernels behind dispatch.** Startup now runs CPUID/XCR0 discovery and selects a compatible kernel before entering the existing option parser. Unsupported CPUs can request only standalone `--cpu-info`, `--help`, or `-h`; inference and unknown kernel selections exit with status 2 before optimized parsing/loading. The diagnostics and gate use integer-only code. No safe inference fallback exists yet, so the X5675 remains unsupported.
  **Evidence:** [P1.3 report](../history/2026-12-04-p1-3-cpu-startup-gate.md), [clean gate and feature tests](../history/evidence/2026-12-04-p1-3-clean-gate-tests.txt), [startup disassembly audit](../history/evidence/2026-12-04-p1-3-isa-safety-audit.txt), [regression and server checks](../history/evidence/2026-12-04-p1-3-final-regression-server.txt).
- [ ] **P1.4 — Establish i5 Q8 reference baseline.** Benchmark the existing CPU path on the Fedora host across controlled P-core/E-core affinity and thread counts.  
  **Evidence:** manifest, raw runs, median/spread and per-core utilization.
- [ ] **P1.5 — Establish X5675 Q8 reference baseline.** Run only a safe SSE4.2/scalar-compatible build after P0 confirms host identity; never test an AVX2-only binary on this CPU.  
  **Evidence:** correctness, throughput and ISA diagnostics.
- [ ] **P1.6 — Add ISA dispatch regression tests.** Test unsupported-feature fallback, feature combinations, hybrid-core topology and failure messages.  
  **Evidence:** automated tests proving no invalid dispatch.
- [ ] **P1.7 — Pin and document upstream Q4 format rules.** Identify exact source commit, block layout, scale representation, quantization math, padding and exporter/loader expectations.  
  **Evidence:** format specification and source file/commit links.
- [ ] **P1.8 — Implement independent Q4_0 reference quantizer.** Build a simple readable reference path before assembly optimization.  
  **Evidence:** known-vector tests and quant/dequant error report.
- [ ] **P1.9 — Add Q4_0 file/container metadata.** Add versioned storage metadata with explicit type, dimensions, offsets and validation; preserve old Q8 compatibility.  
  **Evidence:** old-file regression, new-file round trip and malformed-file rejection.
- [ ] **P1.10 — Implement Q4_0 AVX2 CPU kernel.** Port/author the i5 fast path with shape/tail/alignment handling.  
  **Evidence:** kernel parity tests over representative and adversarial shapes.
- [ ] **P1.11 — Implement Q4_0 safe CPU fallback.** Add SSE4.2 or scalar execution for X5675 as appropriate; do not introduce unsupported instructions.  
  **Evidence:** same reference output on X5675 and i5 within declared tolerance.
- [ ] **P1.12 — Add mixed per-tensor Q4/Q8 policy.** Store and expose actual precision for every tensor; ensure sensitive tensors can remain high precision.  
  **Evidence:** manifest inspection and mixed-layout correctness tests.
- [ ] **P1.13 — Add quantization quality gate.** Compare BF16/F16 reference where available using logit error, cosine/KL, perplexity and task-level checks.  
  **Evidence:** repeatable quality report with thresholds declared before runs.
- [ ] **P1.14 — Benchmark CPU quantization.** Compare Q8, Q4_0 and justified Q5/Q6 candidates across single/multi-thread, affinity and context.  
  **Evidence:** raw + summarized results for both systems, no extrapolated speedup claims.
- [ ] **P1.15 — Evaluate further formats.** Only prototype Q4_K/Q5_K/Q6_K after Q4_0 is correct and measurable.  
  **Evidence:** decision to proceed or defer based on Pareto value.
- [ ] **P1.16 — Document CPU support boundaries.** Update feature matrix and usage docs with exact ISA/build/model scope.  
  **Acceptance:** both CPU tiers have explicit tested support or honest limitations; existing Q8 regression preserved.

## References

- [CPU quantization research](../research/2026-12-03-cpu-quant-hybrid.md)
- [Hardware architecture](../research/2026-12-03-heterogeneous-memory-residency.md)
- [Benchmark protocol](../benchmarks/README.md)
- [Feature matrix](../FEATURES.md)
