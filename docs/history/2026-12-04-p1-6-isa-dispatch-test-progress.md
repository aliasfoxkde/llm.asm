# P1.6 — ISA dispatch regression test progress

- **Date:** 2026-12-04
- **Task ID:** P1.6 (in progress; not complete)
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Start commit:** `a924517`
- **End commit:** `6067813`
- **Agent/runtime:** Codex; exact model/runtime version unknown
- **Skills used:** repository `task-execution`, `hardware-inventory`, and `docs-maintenance`
- **Tools:** `ssh`, `scp`, Fedora `make`/NASM/`ld`, Python test scripts, `taskset`, `objdump`, `rg`, `sha256sum`, shell
- **Scope:** add regression coverage for feature combinations, fail-closed unsupported requests, failure reporting, and i5 hybrid-core behavior
- **Evidence class:** source-verified, test-verified, runtime-observed

## Progress

The existing nine CPUID/XCR0 decoder cases and nine startup-policy cases are now supplemented with a production `cpu_reject_startup` route test. The test verifies the exact diagnostic and exit status 2. The CPU inventory test pins the actual executable to one Fedora P core and one E core, compares the usable ISA flags, and confirms both select `AVX2_Q8`. The shared CPU module has no VEX instructions, and main disassembly still places CPU detection and selection before the optimized parser.

The unsupported-CPU behavior is fail-closed because the project has no compatible fallback family yet. This progress does **not** complete P1.6's fallback-selection acceptance criterion; that test must be added after a safe SSE4.2/scalar Q8 backend exists. The X5675 was not used for inference.

## Validation

- Clean `BUILD=build-p1-6` CPU gate, decoder, and topology tests passed.
- Regression wrapper: 5/5 checks (four goldens and 27/27 snapshot checks).
- CPU server responses: 16/16 passed.
- Final binary SHA-256: `d9b45306c0fba3375735772e6aa295d3636f2856302e5ec7e08a1081288b43c4`.

See [test and regression output](evidence/2026-12-04-p1-6-cpu-dispatch-tests.txt) and [hybrid-core output](evidence/2026-12-04-p1-6-hybrid-core-dispatch.txt).

## Next task

Implement and validate an SSE4.2/scalar-compatible Q8 backend on the supported Fedora host, with a build-time forced-path correctness test and whole-binary ISA audit. Only then run the X5675 baseline and add fallback-selection coverage. Keep Volta stress tests and hybrid scheduling gated.
