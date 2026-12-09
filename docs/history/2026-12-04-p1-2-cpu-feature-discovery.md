# P1.2 CPU feature discovery

- **Date:** 2026-12-04
- **Task ID:** P1.2
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Start commit:** `89ac640` (P1.1 audit)
- **End commit:** commit containing this record
- **Build source:** P0 scratch snapshot at `97b2e542a6f38766bd078931f07d356d9c11e45f` plus copied P1.2 working changes; scratch has no Git metadata
- **Agent/runtime:** Codex CLI 0.149.0; model identifier unavailable
- **Skills:** repository `task-execution`, `hardware-inventory`, `benchmarking`, `docs-maintenance`; global `iterative-system-enhancement` and `mattpocock-skills:tdd` (`/home/mkinney/.codex/plugins/cache/mattpocock/mattpocock-skills/1.3.2/skills/engineering/tdd/SKILL.md`) were read and used for scoped implementation, resource checks, test-first feature decoding and durable evidence
- **Tools:** `exec_command`, SSH/scp alias `fedora`, `make`, NASM, `ld`, Python, `readelf`, `objdump`, `rg`, `sha256sum`, `taskset`, `nice`; no MCP route, subagents or X5675/GPU inference execution
- **Scope:** add safe CPUID/XCR0 discovery, a read-only `--cpu-info` report, and deterministic mocked decoding coverage

## Implementation

Added `shared/cpu_features.asm` and its interface/constants file. `cpu_detect` reads vendor, family/model, SSE4.2, AVX, AVX2, FMA, F16C, OSXSAVE and XCR0 state. It executes XGETBV only when CPUID reports both OSXSAVE and AVX. `cpu_decode` is a pure integer decoder with a stable input/output record used by the mocked tests. The current compatible family is reported as `AVX2_Q8` only when AVX2, FMA3, F16C and XMM/YMM OS state are all usable; otherwise it reports unsupported because no fallback kernel exists yet.

The Linux CLI now accepts `--cpu-info` without loading a model and reports the vendor, family/model, hardware feature bits, OS-enabled AVX state and selected family. CPU discovery runs at `_start`; the decoder object contains no VEX instructions, and `objdump` found no vector opcodes in the integer-only information formatting path. The application still needs P1.3's early execution gate before this binary can safely reject unsupported inference on a non-AVX CPU. Do not run model inference on the T5500.

## Validation

- `make FAST_Q8=1 test-cpu-features` passed: nine deterministic CPUID/XCR0 cases (supported AVX2, SSE4.2-only, missing FMA, missing F16C, missing OSXSAVE, incomplete XCR0, leaf bound, extended family/model, and absent leaf 1) plus live Fedora `--cpu-info` output.
- Fedora result: `GenuineIntel`, family 6, model 183; SSE4.2, AVX, AVX2, FMA, F16C, OSXSAVE, AVX state and AVX2 usability all reported present; selected family `AVX2_Q8`.
- The CPU server response suite passed 16/16 tests with the detector integrated.
- The regression wrapper passed 5/5 checks on the final build (four exact token goldens and 27 snapshot checks).
- Current Fedora CPU executable SHA-256: `b7f74397810a0a97b7fa7da5cae710d11e4b3dcc099cbc7220a83f3d341a76b3`.
- A clean `BUILD=build-p1-2-clean` build and `test-cpu-features` run passed, confirming all test-target prerequisites are declared.
- Static disassembly confirmed `cpu_features.o` contains CPUID and guarded XGETBV, with no VEX opcodes. The CLI startup calls detection before entering the option parser.

The first test link exposed a missing dependency on `syscalls.o` for the CPU-info formatter; the Makefile test target was corrected and then passed. The diagnostic is retained in [the link log](evidence/2026-12-04-p1-2-test-link-dependency.txt).

## Evidence and files

- Sources: `shared/cpu_features.asm`, `shared/cpu_features.inc`, `01-qwen3-inference/main.asm`, `01-qwen3-inference/test_cpu_features.asm`, `scripts/test_cpu_features.py`, and `Makefile`.
- [Mock/live test and build hash](evidence/2026-12-04-p1-2-final-build-info.txt)
- [Clean build test](evidence/2026-12-04-p1-2-clean-build.txt)
- [CPUID/XGETBV and startup disassembly audit](evidence/2026-12-04-p1-2-isa-safety-audit.txt)
- [Server tests](evidence/2026-12-04-p1-2-fedora-server-tests-final.txt)
- [Combined golden/snapshot regression](evidence/2026-12-04-p1-2-fedora-combined-regress-final.txt)
- [Earlier test-first build dependency finding](evidence/2026-12-04-p1-2-test-link-dependency.txt)

## Next task

P1.3 — prevent unsupported inference execution before VEX code can run; preserve the integer-only CPU-info route and test early failure on mocked unsupported features. Runtime tests on X5675 remain prohibited until the selected build is proven safe.
