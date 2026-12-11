# P1.1 safe CPU ISA audit

- **Date:** 2026-12-04
- **Task ID:** P1.1
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Source commit inspected:** `97b2e542a6f38766bd078931f07d356d9c11e45f`
- **Repository baseline commit:** `4da4ed6` (P0.11 Qwen3 CPU baseline and harness fix)
- **Audited build:** Fedora CPU ELF `build/asm-llm`, SHA-256 `d1481dad6cb33e397c438d8d5ccdbf6b079b63a66ae852a9c86f9cd52bb09207`
- **Agent/runtime:** Codex CLI 0.149.0; model identifier unavailable
- **Skills:** repository `task-execution`, `hardware-inventory`, `benchmarking`, and `docs-maintenance` skills plus `iterative-system-enhancement` (`/home/mkinney/.codex/skills/iterative-system-enhancement/SKILL.md`) were read/used for scoped task execution, evidence and safety gate handling
- **Tools:** shell/`exec_command`, SSH alias `fedora`, `git`, `rg`, `readelf`, `objdump`, `sha256sum`, Makefile inspection; no MCP route, subagents or runtime hardware test
- **Method:** source inspection, NASM/Make configuration inspection, `readelf`, linked/object `objdump`, source and disassembly search for feature discovery instructions. No binary was executed on the T5500.

## Finding

The current CPU binary has **no runtime feature dispatch** and no CPUID, OSXSAVE/XGETBV, or equivalent feature-state check in the CPU sources or decoded executable. The entry point is `_start` in `01-qwen3-inference/main.asm`; it begins with general-purpose register and memory operations, then parses options. The generated `main.o` already has VEX scalar instructions (`vmovss` in the `--temp`/`--topp` parsing path). The inference path unconditionally calls the shared vector math and matmul modules. The binary therefore has no safe “pre-dispatch” baseline: its reachable execution requires the features used by the full linked engine.

The required current baseline is:

- **AVX2**, including 256-bit integer operations such as `vpmaddubsw`, `vpmaddwd`, `vpsignb`, and `vpmovsxbd`.
- **FMA3**, including `vfmadd*` and `vfnmadd*` math and matmul operations.
- **F16C**, including `vcvtph2ps` for v2 `.asmbin` FP16 scales.
- **OS-enabled AVX state:** a safe future detector must verify AVX/OSXSAVE in CPUID and XMM/YMM state in XCR0 before selecting these instructions.

The project README independently documents AVX2 + FMA + F16C. The Makefile assembles NASM modules with `-DFAST_Q8=$(FAST_Q8)` and no compiler `-march` flags. `FAST_Q8=1` selects the AVX2 INT8×INT8 matmul; `FAST_Q8=0` selects an AVX2+FMA FP32-activation matmul and still retains AVX2 vector math and the FP16-scale conversion path. It is a numerical-mode toggle, not an ISA fallback. The current source does not require AVX-512 or VNNI.

**T5500 consequence:** the Xeon X5675 inventory reports SSE4.2 and no AVX. The current executable must not be run there. P1.2/P1.3 and a tested SSE4.2/scalar path are required before P1.5 can run. This audit caused no hardware stress and no runtime test on the T5500.

## Evidence

- [Fedora object and executable audit](evidence/2026-12-04-p1-1-fedora-isa-audit.txt) records build configuration, entry address, executable/object hashes, absent CPUID/XGETBV checks and representative decoded instructions.
- Source: [Makefile](../../Makefile), [entry/CLI path](../../01-qwen3-inference/main.asm), [CPU requirements](../../01-qwen3-inference/README.md), [math kernels](../../shared/math.asm), [matmul kernels](../../shared/matmul.asm).
- Fedora build was produced with `FAST_Q8=1` by the existing Make/NASM/link path. No C compiler flags apply to this pure-assembly target.
- No test was added for this read-only audit; P1.2 will add mocked CPU-feature tests and actual host detection.

## Next task

P1.2 — implement CPU feature discovery, including OS-enabled vector-state checks and reporting. P1.3 must then isolate any AVX2/FMA/F16C path so the detector and fallback remain safe before optimized dispatch.
