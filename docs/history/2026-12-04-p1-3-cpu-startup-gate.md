# P1.3 — CPU startup ISA gate

- **Date:** 2026-12-04
- **Task ID:** P1.3
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Start commit:** `853d750`
- **End commit:** pending commit for this change
- **Agent/runtime:** Codex; exact model/runtime version unknown
- **Skills used:** repository `task-execution`, `hardware-inventory`, and `docs-maintenance`; TDD workflow was used for the gate tests
- **Tools:** shell, `scp`/`ssh` to the Fedora i5 scratch checkout, NASM, GNU `ld`, `make`, Python test scripts, `objdump`, `rg`, `sha256sum`, `git`, `apply_patch`
- **Scope:** choose/reject the existing AVX2 Q8 path before any normal CLI parsing, loader or optimized inference code can run
- **Evidence class:** source-verified, test-verified, runtime-observed

## Implementation

`_start` now performs CPUID/XCR0 discovery and calls `cpu_startup_action` before entering the existing parser. The supported AVX2/FMA3/F16C path proceeds. Unsupported machines are restricted to standalone `--cpu-info`, `--help` and `-h`; model requests, missing or additional arguments, and unknown kernel IDs report an unsupported-kernel error and exit with status 2. The diagnostics and selection routine contain no VEX instructions. The Makefile now tracks `cpu_features.inc` for the affected objects so clean and incremental builds use the same interface definitions.

No scalar/SSE inference fallback was added. The Xeon X5675 is still unsupported for inference, and no inference binary was run on it.

## Validation

- Clean Fedora build and `make BUILD=build-p1-3-final FAST_Q8=1 test-cpu-gate test-cpu-features`: passed. Nine mocked startup-policy cases, nine mocked CPUID/XCR0 cases, supported `--cpu-info`, and public help route passed. The live Fedora report identified GenuineIntel family 6 model 183 and selected `AVX2_Q8`.
- Regression wrapper on the supported Fedora CPU: 5/5 checks passed (four golden prompts and 27/27 snapshot checks). PPL, PTX, architecture, and fuzz checks were skipped in this P1.3 regression invocation.
- Server response suite: 16/16 passed in 45.092 seconds with the pinned Qwen3 model.
- Disassembly shows the `cpu_detect` and `cpu_startup_action` calls before the `.cpu_gate_passed` label; the only normal parser edge is after the `RUN` result. No VEX mnemonics were found in `cpu_features.o`.
- Final P1.3 executable SHA-256: `a6433bd6c97c3123babe8f34c9424bbba8bdc742a7216be6dbd2a19c82bfec88`.

A first scratch build used a stale root-level `cpu_features.inc` in the Fedora scratch tree, which shadowed the updated shared include. The include was synchronized, and the final validation used a newly created build directory. The mock test then exposed that unknown nonzero kernel IDs were not rejected; the startup selector was tightened and all nine cases passed.

## Evidence and files

- Implementation: `01-qwen3-inference/main.asm`, `01-qwen3-inference/test_cpu_gate.asm`, `shared/cpu_features.asm`, `shared/cpu_features.inc`, `Makefile`, `scripts/test_cpu_gate.py`
- [Clean build and gate tests](evidence/2026-12-04-p1-3-clean-gate-tests.txt)
- [Instruction safety audit](evidence/2026-12-04-p1-3-isa-safety-audit.txt)
- [Regression and server checks](evidence/2026-12-04-p1-3-final-regression-server.txt)
- [Initial red test/build evidence](evidence/2026-12-04-p1-3-red-test.txt)

## Next task

P1.4 — benchmark the existing Q8 CPU path on Fedora with controlled P-core/E-core affinity and thread counts. P1.5 remains blocked until a safe SSE4.2/scalar fallback exists; do not run inference on the X5675.
