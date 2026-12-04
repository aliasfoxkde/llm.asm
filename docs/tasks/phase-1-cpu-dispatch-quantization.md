# P1 — CPU portability, dispatch and quantization

**Phase status:** doing (P1.1–P1.4 and P1.7–P1.10 complete; P1.5 blocked; P1.6 in progress)
**Prerequisites:** P0.18 accepted the inventory with unresolved target-specific items explicitly blocked; exact source and model formats are pinned.
**Primary output:** safe CPU execution and independently validated quantization paths on both CPU generations.

## Checklist

- [x] **P1.1 — Define safe baseline ISA.** The audited P0 binary had no runtime dispatch or CPUID/OSXSAVE/XGETBV check. Startup argument parsing already contained VEX instructions, and linked kernels contained AVX2, FMA3 and F16C. The current CPU floor is x86-64 with AVX2 + FMA3 + F16C and OS-enabled XMM/YMM state; SSE4.2 alone is insufficient. `FAST_Q8=0` is not a safe fallback because it retains AVX2/FMA and FP16 scale conversion. P1.2 now reports CPU features; P1.3 must still gate inference before optimized code. No X5675 execution was attempted.
  **Evidence:** [P1.1 audit report](../history/2026-12-04-p1-1-safe-isa-audit.md), [Fedora object/binary audit](../history/evidence/2026-12-04-p1-1-fedora-isa-audit.txt).
- [x] **P1.2 — Implement CPU feature discovery.** `cpu_detect` records vendor/family/model, SSE4.2, AVX, AVX2, FMA, F16C, OSXSAVE and XCR0-enabled AVX state. `--cpu-info` reports the facts and compatible kernel family. Nine deterministic mocked CPUID/XCR0 cases and live Fedora output pass. Feature discovery is not yet an inference guard; P1.3 owns safe dispatch.
  **Evidence:** [P1.2 report](../history/2026-12-04-p1-2-cpu-feature-discovery.md), [mock/live test output](../history/evidence/2026-12-04-p1-2-final-build-info.txt), [instruction-safety audit](../history/evidence/2026-12-04-p1-2-isa-safety-audit.txt).
- [x] **P1.3 — Isolate optimized kernels behind dispatch.** Startup now runs CPUID/XCR0 discovery and selects a compatible kernel before entering the existing option parser. Unsupported CPUs can request only standalone `--cpu-info`, `--help`, or `-h`; inference and unknown kernel selections exit with status 2 before optimized parsing/loading. The diagnostics and gate use integer-only code. No safe inference fallback exists yet, so the X5675 remains unsupported.
  **Evidence:** [P1.3 report](../history/2026-12-04-p1-3-cpu-startup-gate.md), [clean gate and feature tests](../history/evidence/2026-12-04-p1-3-clean-gate-tests.txt), [startup disassembly audit](../history/evidence/2026-12-04-p1-3-isa-safety-audit.txt), [regression and server checks](../history/evidence/2026-12-04-p1-3-final-regression-server.txt).
- [x] **P1.4 — Establish i5 Q8 reference baseline.** Captured fixed-token Qwen3-0.6B Q8 decode runs on P-core-only, E-core-only and mixed affinity at 1, 4 and 8 threads, with three repetitions per profile. The host was under substantial shared load, so the results are a provisional reference and do not support selecting a default thread policy.
  **Evidence:** [P1.4 report](../history/2026-12-04-p1-4-fedora-cpu-baseline.md), [JSON manifest with all raw runs and host per-CPU busy deltas](../history/evidence/2026-12-04-p1-4-fedora-cpu-baseline.json).
- [ ] **P1.5 — Establish X5675 Q8 reference baseline.** **Blocked:** scalar math and Q8 row kernels now exist as standalone objects, but the complete inference executable still uses AVX2/FMA3/F16C and has no safe backend dispatch. Integrate and validate the full baseline path before any X5675 inference; never test an AVX2-only binary on this CPU.
  **Subtasks:**
  - [x] **P1.5a — Audit the complete safe-backend boundary.** Mapped the full CPU inference call path and confirmed `FAST_Q8=0` remains AVX2/FMA/F16C. Scan: 675 VEX-encoded source lines across the core files. No emulator is installed; no inference or benchmark ran, and X5675 remains untouched.
    **Evidence:** [P1.5a report](../history/2026-12-04-p1-5-safe-backend-audit.md), [source/tool audit](../history/evidence/2026-12-04-p1-5-safe-backend-audit.txt).
  - [x] **P1.5b — Implement baseline-safe scalar math primitives.** Added standalone `_safe` variants for exp/sin/cos/log, RoPE setup/application, RMSNorm, softmax, SiLU, vector add, argmax and top-p sampling. Interfaces match the existing argument/result conventions; no inference dispatch is enabled yet.
    - [x] **P1.5b1 — Add scalar expf and math/vector primitives.** Added x87 `fast_expf_scalar_safe` plus SSE2 scalar RoPE application, RMSNorm, softmax, SiLU and vector addition. These functions are standalone and not wired into inference.
      **Evidence:** [P1.5b1 work record](../history/2026-12-04-p1-5b1-scalar-math.md), [test and ISA audit output](../history/evidence/2026-12-04-p1-5b1-scalar-math.txt).
    - [x] **P1.5b2 — Add scalar transcendental and RoPE-frequency helpers.** Added baseline-safe x87 sin/cos, log/exp, frequency initialization, YaRN adjustment and RoPE table generation. The object remains standalone and is not wired into inference.
      **Evidence:** [P1.5b2 work record](../history/2026-12-04-p1-5b2-transcendentals-rope.md), [test and ISA audit output](../history/evidence/2026-12-04-p1-5b2-transcendentals-rope.txt).
    - [x] **P1.5b3 — Add scalar selection helpers.** Added first-index-tie argmax and xorshift64* top-p sampling; deterministic comparisons matched the AVX2 reference for 128 trials across vocabulary sizes, temperatures and top-p values.
      **Evidence:** [P1.5b3 work record](../history/2026-12-04-p1-5b3-scalar-selection.md), [safe/AVX2 comparison output](../history/evidence/2026-12-04-p1-5b3-scalar-selection.txt).
    **Acceptance:** scalar objects contain no VEX/AVX mnemonics; edge, numerical and deterministic sampling comparisons pass.
    **Evidence:** [P1.5b1](../history/2026-12-04-p1-5b1-scalar-math.md), [P1.5b2](../history/2026-12-04-p1-5b2-transcendentals-rope.md), [P1.5b3](../history/2026-12-04-p1-5b3-scalar-selection.md).
    **Next atomic work:** P1.5c — baseline-safe Q8 matmul and FP16 scale decoding.
  - [x] **P1.5c — Implement baseline-safe Q8 matmul and FP16 scale decoding.** Added software binary16 conversion, row dequantization, and scalar Q8×FP32 row-range matmul. Tests cover FP16 edge classes, K=32/64/256, v1 FP32 scale payloads, the shared v2/v3 FP16 payload mode, full and partial rows, and independent reference values. Both safe object and test binary pass the VEX/AVX audit.
    **Evidence:** [P1.5c work record](../history/2026-12-04-p1-5c-scalar-q8.md), [forced-rebuild test output](../history/evidence/2026-12-04-p1-5c-scalar-q8.txt).
  - [ ] **P1.5d — Make transformer, attention, serving and startup safe.** Remove remaining unsupported instructions from the selected fallback path and preserve existing inference behavior.
    - [x] **P1.5d1 — Convert startup, serving and syscall scalar floating-point instructions.** Replaced scalar VEX instructions in `main.asm`, `serve.asm` and `syscalls.asm` with legacy SSE equivalents; retained optimized AVX2/GPU paths outside this bounded slice. The three sources assemble and no VEX vector mnemonics remain in these files.
      **Evidence:** [P1.5d1 record](../history/2026-12-04-p1-5d1-scalar-sse.md), [build and regression output](../history/evidence/2026-12-04-p1-5d1-scalar-sse.txt).
    - [x] **P1.5d2 — Convert transformer scalar floating-point setup operations.** Replaced scalar XMM VEX instructions used for RoPE/RMS parameters and attention scaling with legacy SSE; direct AVX2 vector kernels remain separately gated.
      **Evidence:** [P1.5d2 record](../history/2026-12-04-p1-5d2-transformer-scalar.md), [build and regression output](../history/evidence/2026-12-04-p1-5d2-transformer-scalar.txt).
    - [x] **P1.5d3 — Implement and validate baseline-safe attention primitives.** Added scalar dot product and SAXPY for attention score and weighted-value accumulation; standalone C oracle checks and 128 deterministic AVX2 comparisons passed. The AVX2 comparator checks runtime support before calling optimized routines.
      **Evidence:** [P1.5d3 record](../history/2026-12-04-p1-5d3-scalar-attention.md), [math/ISA test output](../history/evidence/2026-12-04-p1-5d3-scalar-attention.txt).
    - [ ] **P1.5d4 — Integrate safe scalar math, selection and Q8 kernels through transformer/threadpool inference.** Preserve outputs and verify threading behavior.
      - [x] **P1.5d4a — Add isolated scalar Q8 threadpool execution.** Added explicit `tp_matmul_q8_0_scalar_safe` entry, which bypasses activation quantization and routes single/multiple worker row ranges to the safe Q8×FP32 kernel. A synthetic v2-style FP16-scale fixture matches an independent oracle at 1 and 3 threads. Not yet selected by model inference.
        **Evidence:** [P1.5d4a record](../history/2026-12-04-p1-5d4a-scalar-threadpool.md), [threadpool test output](../history/evidence/2026-12-04-p1-5d4a-scalar-threadpool.txt).
      - [ ] **P1.5d4b — Wire safe scalar math and selection into transformer/inference.** Keep dispatch gated until all model-forward operations have baseline-safe implementations.
      - [ ] **P1.5d4c — Wire the safe Q8 threadpool path into transformer projection calls.** Add layer-to-logit tests after all dependent tensor operations have safe paths.
  - [ ] **P1.5e — Add fallback dispatch and full-binary ISA proof.** Test mocked feature selection, baseline-host execution and final executable instruction audit before allowing any X5675 run.
  **Next atomic work:** P1.5d4b — wire baseline-safe math and selection through transformer/inference while preserving AVX2 dispatch; then P1.5d4c and P1.5e full-binary ISA proof. Only after those pass may X5675 inference and the requested baseline run.
  **Evidence for parent completion:** correctness, throughput and ISA diagnostics on X5675 and i5.
- [ ] **P1.6 — Add ISA dispatch regression tests.** Progress: feature combinations, unsupported-request decisions, the rejection message/status, and live P/E-core selection are tested. The current dispatcher has no compatible fallback family, so fallback-selection coverage remains pending its implementation.
  **Evidence:** [P1.6 progress report](../history/2026-12-04-p1-6-isa-dispatch-test-progress.md), [test and regression results](../history/evidence/2026-12-04-p1-6-cpu-dispatch-tests.txt), [P/E core inventory output](../history/evidence/2026-12-04-p1-6-hybrid-core-dispatch.txt).
- [x] **P1.7 — Pin and document upstream Q4 format rules.** Pinned `ggml-org/llama.cpp` at `7a7142b20f012d06e9a351e3ab0bc9b6553b9475`; documented Q4_0 block/scale/nibble rules, deterministic reference math, row sizing, GGUF alignment, and the mismatch with this project's custom Q8 `.asmbin` layout.
  **Evidence:** [Q4_0 format research](../research/2026-12-04-q4-0-upstream-format.md), [source commit and file hashes](../history/evidence/2026-12-04-p1-7-q4-0-source-pin.txt).
- [x] **P1.8 — Implement independent Q4_0 reference quantizer.** Added a dependency-free Python reference quantizer/dequantizer with explicit float32 operations, block shape and finite-value checks. Five known-vector/input-validation tests cover zero (including negative-zero scale), signed constants, signed-extremum tie behavior, nibble order and truncation. A seeded 4096-value report records packed bytes and quant/dequant error. This remains a readable oracle; it is not integrated into the exporter or loader.
  **Evidence:** [P1.8 report](../history/2026-12-04-p1-8-q4-0-reference.md), [test output](../history/evidence/2026-12-04-p1-8-q4-0-reference-tests.txt).
- [x] **P1.9 — Add Q4_0 file/container metadata.** Added opt-in v3 descriptors and selected-tensor Q4_0 export while preserving default v1/v2 export. The assembly runtime validates the complete F32/Q8 descriptor inventory, dimensions, dtype/layout, byte lengths, exact legacy-layout offsets and nonoverlapping ranges. Generated v1/v2/v3 Q8 fixtures load and run; seven malformed v3 descriptor/header mutations reject with status 2. A Q4_0 fixture round-trips its metadata and remains rejected by model inference until P1.12 integrates the per-tensor path; P1.10's kernel is standalone and P1.11 fallback remains pending.
  **Evidence:** [P1.9 implementation and validation record](../history/2026-12-04-p1-9-metadata-progress.md), [export/runtime tests](../history/evidence/2026-12-04-p1-9-metadata-export-tests.txt), [math/Q8 regression](../history/evidence/2026-12-04-p1-9-math-regression.txt).
  **Evidence:** old-file regression, new-file round trip and malformed-file rejection.
- [x] **P1.10 — Implement Q4_0 AVX2 CPU kernel.** Added `matmul_q4_0_range`, which decodes 18-byte Q4_0 blocks, expands the two nibble halves, applies FP16 scales, and accumulates FP32 vector products. A generic C test harness checks CPU AVX2/FMA/F16C before calling the AVX2 object, so it safely skips instead of executing on X5675-class CPUs. Six K/row shapes, full and partial row ranges, adversarial rows, and deliberately misaligned activation/output buffers pass against the Python reference. The standalone kernel is not wired into model inference; the loader still rejects Q4_0 files.
  **Evidence:** [P1.10 kernel record](../history/2026-12-04-p1-10-q4-0-avx2-kernel.md), [AVX2 parity results](../history/evidence/2026-12-04-p1-10-q4-0-avx2-parity.txt).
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
